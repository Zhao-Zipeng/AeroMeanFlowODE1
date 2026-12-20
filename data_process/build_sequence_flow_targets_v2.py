#!/usr/bin/env python3
"""Route A: Build lightweight Target V2 multi-target cache indexed into YOPO_Sequence_Dataset.

Does NOT copy the 184 GB sequence depth images. Instead:
1. Deterministically samples valid temporal windows from YOPO_Sequence_Dataset/data/splits/<dataset_id>
   (preserving strict map-level train/val separation with zero map leakage).
2. Runs the frozen AERO reference checkpoint + GPU differentiable ESDF YOPOLoss + canonical Target V2
   multi-target candidate selection (identical to build_flow_targets_v2_full.py).
3. Saves resumable compact sharded NPZ target caches (params/weights/valid_mask/primitive_valid)
   plus manifest, metadata, and fixed diagnostic_manifest.json + diagnostic_noise.pt.

Example (quick smoke):
  python data_process/build_sequence_flow_targets_v2.py --train-windows 1000 --val-windows 300 \
    --output-dir flow_targets_seq_smoke
Example (formal Route A cache):
  python data_process/build_sequence_flow_targets_v2.py --dataset-id pemtrs_history_k10_v5 \
    --train-windows 240000 --val-windows 10000 --output-dir flow_targets_seq_v5
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from ruamel.yaml import YAML

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from config.config import cfg
from data_process.build_flow_targets import AeroCandidateEvaluator
from data_process.build_flow_targets_v2_full import (
    TARGET_V2_GENERATION_SEMANTICS,
    atomic_write_json,
    atomic_write_yaml,
)
from loss.loss_function import YOPOLoss
from policy.aero_flow_sequence_dataset import extract_episode_physical_state
from policy.flow_checkpoint import load_aero_checkpoint
from policy.flow_targets import configuration_snapshot, generate_seeds
from policy.flow_targets_v2 import VERSION, select_quality_targets


DEFAULT_SEQ_DIR = Path("/home/zp/AERO/AERO_FLOW/YOPO_Sequence_Dataset")
DEFAULT_AERO_CKPT = ROOT / "saved/YopoDROMoE_27/epoch150.pth"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def resize_depth_90_to_96(depth_hw: np.ndarray) -> np.ndarray:
    """Resize [H,W] float32 depth (90x160 -> 96x160) to match AeroFlowNetwork input."""
    if depth_hw.shape == (96, 160):
        return depth_hw[None].astype(np.float32, copy=False)
    tensor = torch.from_numpy(np.ascontiguousarray(depth_hw, dtype=np.float32))[None, None]
    resized = F.interpolate(tensor, size=(96, 160), mode="bilinear", align_corners=False)
    return resized[0].numpy()


def sample_split_windows(
    seq_root: Path,
    dataset_id: str,
    split: str,
    max_windows: int,
    seed: int,
    min_frame_idx: int = 0,
) -> list[dict]:
    """Deterministically sample balanced windows across episodes & maps in a split."""
    split_file = seq_root / "data/splits" / dataset_id / f"{split}.json"
    if not split_file.is_file():
        raise FileNotFoundError(f"Missing sequence split file: {split_file}")
    episodes = json.loads(split_file.read_text(encoding="utf-8"))
    if not episodes:
        raise ValueError(f"Empty sequence split: {split_file}")

    # Group episodes by map_id for balanced coverage across all maps in this split.
    by_map: dict[int, list[dict]] = {}
    for ep in episodes:
        by_map.setdefault(int(ep["map_id"]), []).append(ep)
    map_ids = sorted(by_map)
    rng = np.random.default_rng(seed + (0 if split == "train" else 1009))

    # Build candidate pool per map and draw evenly across maps.
    per_map_quota = max(1, (max_windows + len(map_ids) - 1) // len(map_ids))
    selected: list[dict] = []
    for map_id in map_ids:
        map_eps = list(by_map[map_id])
        rng.shuffle(map_eps)
        map_candidates: list[tuple[dict, int]] = []
        for ep in map_eps:
            indices = [int(idx) for idx in ep["window_end_indices"] if int(idx) >= min_frame_idx]
            if not indices:
                continue
            for idx in indices:
                map_candidates.append((ep, idx))
        if not map_candidates:
            continue
        if len(map_candidates) > per_map_quota:
            chosen_idx = rng.choice(len(map_candidates), size=per_map_quota, replace=False)
            chosen_idx.sort()
            map_candidates = [map_candidates[int(i)] for i in chosen_idx]
        env_id = map_id // 10
        scene_id = map_id % 10
        for ep, frame_idx in map_candidates:
            sample_key = f"{ep['episode_id']}@{frame_idx}"
            sample_id = hashlib.sha256(sample_key.encode("utf-8")).hexdigest()[:16]
            selected.append({
                "sample_id": sample_id,
                "episode_id": ep["episode_id"],
                "data_path": ep["data_path"],
                "frame_index": frame_idx,
                "map_id": map_id,
                "environment_id": env_id,
                "scene_id": scene_id,
            })

    # Trim to exact max_windows while preserving deterministic order grouped by episode (fast IO).
    if len(selected) > max_windows:
        keep = rng.choice(len(selected), size=max_windows, replace=False)
        keep.sort()
        selected = [selected[int(i)] for i in keep]

    # Sort by (data_path, frame_index) so each episode NPZ is read only once during target generation!
    selected.sort(key=lambda r: (r["data_path"], r["frame_index"]))
    for i, row in enumerate(selected):
        row["index"] = i
    return selected


def build_split_targets(
    split: str,
    rows: list[dict],
    seq_root: Path,
    output_dir: Path,
    model,
    evaluator: AeroCandidateEvaluator,
    aero_evaluator: AeroCandidateEvaluator,
    settings: dict,
    device: torch.device,
    shard_size: int = 10000,
    batch_infer_size: int = 64,
    resume: bool = True,
) -> dict:
    """Compute canonical Target V2 multi-target arrays in resumable shards."""
    split_dir = output_dir / split
    split_dir.mkdir(parents=True, exist_ok=True)
    total = len(rows)
    num_shards = (total + shard_size - 1) // shard_size
    max_targets = int(settings["target_num_max"])
    tolerance = float(settings.get("quality_tolerance", 1e-6))

    # Cache the currently open episode NPZ in memory (rows are sorted by data_path).
    loaded_path: str | None = None
    loaded_npz: dict[str, np.ndarray] | None = None

    def get_frame(data_path: str, frame_idx: int):
        nonlocal loaded_path, loaded_npz
        if loaded_path != data_path:
            full = seq_root / data_path
            with np.load(full) as z:
                loaded_npz = {
                    "depth": np.array(z["depth"], dtype=np.float32),
                    "position_world": np.array(z["position_world"], dtype=np.float32),
                    "rotation_world_body": np.array(z["rotation_world_body"], dtype=np.float32),
                    "aero_recorded_state_physical": extract_episode_physical_state(z),
                }
            loaded_path = data_path
        depth = resize_depth_90_to_96(loaded_npz["depth"][frame_idx])
        pos = loaded_npz["position_world"][frame_idx]
        rot = loaded_npz["rotation_world_body"][frame_idx]
        obs = loaded_npz["aero_recorded_state_physical"][frame_idx]
        return depth, pos, rot, obs

    t0 = time.perf_counter()
    shard_meta = []
    valid_primitives_total = 0
    valid_targets_total = 0

    for shard_idx in range(num_shards):
        start_i = shard_idx * shard_size
        end_i = min(total, start_i + shard_size)
        shard_rows = rows[start_i:end_i]
        shard_path = split_dir / f"shard_{shard_idx:04d}.npz"
        if resume and shard_path.is_file():
            with np.load(shard_path) as existing:
                if int(existing["target_params"].shape[0]) == len(shard_rows):
                    valid_primitives_total += int(existing["primitive_valid"].sum())
                    valid_targets_total += int(existing["valid_mask"].sum())
                    shard_meta.append({
                        "shard": shard_idx, "file": shard_path.name,
                        "start": start_i, "end": end_i, "count": len(shard_rows),
                    })
                    print(f"[{split}] skip existing {shard_path.name} ({end_i}/{total})", flush=True)
                    continue

        n = len(shard_rows)
        out_params = np.zeros((n, 15, max_targets, 9), dtype=np.float32)
        out_weights = np.zeros((n, 15, max_targets), dtype=np.float32)
        out_valid_mask = np.zeros((n, 15, max_targets), dtype=np.bool_)
        out_prim_valid = np.zeros((n, 15), dtype=np.bool_)

        with torch.no_grad():
            for b0 in range(0, n, batch_infer_size):
                b1 = min(n, b0 + batch_infer_size)
                sub = shard_rows[b0:b1]
                depths, poss, rots, obss, map_ids = [], [], [], [], []
                for r in sub:
                    d, p, rot, obs = get_frame(r["data_path"], r["frame_index"])
                    depths.append(d)
                    poss.append(p)
                    rots.append(rot)
                    obss.append(obs)
                    map_ids.append(np.array([r["environment_id"], r["scene_id"], 0], dtype=np.int64))

                depth_t = torch.from_numpy(np.stack(depths)).to(device)
                obs_t = torch.from_numpy(np.stack(obss)).to(device)
                prepared = model.state_transform.prepare_input(
                    model.state_transform.normalize_obs(obs_t.clone()))
                prediction, _ = model.forward_baseline(depth_t, prepared)
                baselines = prediction.flatten(2).transpose(1, 2)  # [B, 15, 9]

                for j, r in enumerate(sub):
                    baseline = baselines[j]
                    sample = (depths[j], poss[j], rots[j], obss[j], map_ids[j])
                    proposal_seed = (int(r["sample_id"][:8], 16) + int(settings["generation_seed"])) % (2**31)
                    params, sources = generate_seeds(
                        baseline, model.state_transform.lattice_primitive, settings, proposal_seed)
                    proposal_costs, descriptors, valid, _ = evaluator(params, sample)
                    aero_costs, aero_descriptors, aero_valid, _ = aero_evaluator(baseline[:, None], sample)
                    if not aero_valid.all():
                        # Skip degenerate edge frames safely by marking primitive_valid=False
                        continue
                    selected = select_quality_targets(
                        params, proposal_costs, descriptors, valid, sources, baseline,
                        aero_costs[:, 0], aero_descriptors[:, 0], settings, tolerance)
                    idx_out = b0 + j
                    out_params[idx_out] = selected["target_params"]
                    out_weights[idx_out] = selected["target_weights"]
                    out_valid_mask[idx_out] = selected["valid_mask"]
                    out_prim_valid[idx_out] = selected["valid_mask"].any(axis=-1)

        tmp_path = shard_path.with_suffix(".tmp.npz")
        np.savez(
            tmp_path,
            target_params=out_params,
            target_weights=out_weights,
            valid_mask=out_valid_mask,
            primitive_valid=out_prim_valid,
        )
        tmp_path.replace(shard_path)
        valid_primitives_total += int(out_prim_valid.sum())
        valid_targets_total += int(out_valid_mask.sum())
        shard_meta.append({
            "shard": shard_idx, "file": shard_path.name,
            "start": start_i, "end": end_i, "count": n,
        })
        elapsed = time.perf_counter() - t0
        rate = end_i / max(elapsed, 1e-6)
        eta_min = (total - end_i) / max(rate, 1e-6) / 60.0
        print(
            f"[{split}] saved {shard_path.name} ({end_i}/{total}) | "
            f"{rate:.1f} win/s | ETA {eta_min:.1f} min | "
            f"mean_valid_prim={out_prim_valid.sum(axis=-1).mean():.2f}/15",
            flush=True,
        )

    return {
        "observations": total,
        "shards": shard_meta,
        "mean_valid_primitives": round(valid_primitives_total / max(total, 1), 4),
        "mean_valid_targets_per_primitive": round(valid_targets_total / max(total * 15, 1), 4),
    }


def write_fixed_diagnostics(
    output_dir: Path,
    train_rows: list[dict],
    val_rows: list[dict],
    k_eval: int = 8,
    seed: int = 202612,
) -> dict:
    """Create fixed diagnostic_manifest.json + diagnostic_noise.pt inside output_dir/diagnostics/."""
    diag_dir = output_dir / "diagnostics"
    diag_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    manifest = {"K_eval": k_eval}
    noises = {}
    for split, rows, target_n in (("train", train_rows, 400), ("val", val_rows, 200)):
        count = min(target_n, len(rows))
        chosen = np.sort(rng.choice(len(rows), size=count, replace=False))
        manifest[split] = {
            "count": int(count),
            "samples": [
                {
                    "index": int(rows[int(i)]["index"]),
                    "sample_id": rows[int(i)]["sample_id"],
                    "environment_id": int(rows[int(i)]["environment_id"]),
                    "scene_id": int(rows[int(i)]["scene_id"]),
                    "map_id": int(rows[int(i)]["map_id"]),
                }
                for i in chosen
            ],
        }
        gen = torch.Generator().manual_seed(seed + (1 if split == "val" else 0))
        noises[split] = torch.randn(count, 15, k_eval, 9, generator=gen, dtype=torch.float32)
    noise_path = diag_dir / "diagnostic_noise.pt"
    torch.save(noises, noise_path)
    manifest["diagnostic_noise_sha256"] = sha256_file(noise_path)
    manifest_path = diag_dir / "diagnostic_manifest.json"
    atomic_write_json(manifest_path, manifest)
    return {"diagnostic_dir": str(diag_dir), "manifest": str(manifest_path), "noise": str(noise_path)}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sequence-dataset-dir", type=Path, default=DEFAULT_SEQ_DIR)
    parser.add_argument("--dataset-id", type=str, default="pemtrs_history_k10_v5")
    parser.add_argument("--aero-checkpoint", type=Path, default=DEFAULT_AERO_CKPT)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "flow_targets_seq_v5")
    parser.add_argument("--train-windows", type=int, default=240000)
    parser.add_argument("--val-windows", type=int, default=10000)
    parser.add_argument("--shard-size", type=int, default=10000)
    parser.add_argument("--batch-infer-size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--vertical-goal-weight", type=float, default=0.0,
                        help="Optional persistent world-z Smooth-L1 penalty matching training vertical_goal_weight")
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="Sample & verify split indices only, no GPU compute")
    args = parser.parse_args()

    seq_root = args.sequence_dataset_dir.expanduser().resolve()
    out_dir = args.output_dir.expanduser().resolve()
    aero_ckpt = args.aero_checkpoint.expanduser().resolve()

    train_rows = sample_split_windows(seq_root, args.dataset_id, "train", args.train_windows, args.seed)
    val_rows = sample_split_windows(seq_root, args.dataset_id, "val", args.val_windows, args.seed)
    print(
        f"[PLAN] dataset_id={args.dataset_id} | train={len(train_rows)} windows "
        f"(maps={len({r['map_id'] for r in train_rows})}) | "
        f"val={len(val_rows)} windows (maps={len({r['map_id'] for r in val_rows})})",
        flush=True,
    )
    if args.dry_run:
        return 0

    out_dir.mkdir(parents=True, exist_ok=True)
    atomic_write_json(out_dir / "train_index.json", train_rows)
    atomic_write_json(out_dir / "val_index.json", val_rows)

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    settings = dict(cfg["flow_target"])
    settings["seed_num"] = 256
    settings["seed_ratio"] = {"aero": 0.25, "anchor": 0.25, "sobol": 0.50}
    model = load_aero_checkpoint(aero_ckpt, device, use_flow_matching=False).eval()
    map_keys = {(r["environment_id"], r["scene_id"]) for r in train_rows + val_rows}
    objective = YOPOLoss(map_keys=map_keys).eval()
    evaluator = AeroCandidateEvaluator(objective, 64, vertical_goal_weight=args.vertical_goal_weight)
    aero_evaluator = AeroCandidateEvaluator(objective, 1, vertical_goal_weight=args.vertical_goal_weight)

    train_summary = build_split_targets(
        "train", train_rows, seq_root, out_dir, model, evaluator, aero_evaluator,
        settings, device, shard_size=args.shard_size, batch_infer_size=args.batch_infer_size,
        resume=not args.no_resume,
    )
    val_summary = build_split_targets(
        "val", val_rows, seq_root, out_dir, model, evaluator, aero_evaluator,
        settings, device, shard_size=args.shard_size, batch_infer_size=args.batch_infer_size,
        resume=not args.no_resume,
    )
    diag_info = write_fixed_diagnostics(out_dir, train_rows, val_rows)

    metadata = {
        "format": "aero-sequence-target-v2-v1",
        "version": VERSION,
        "target_v2_generation_semantics": TARGET_V2_GENERATION_SEMANTICS,
        "sequence_dataset_dir": str(seq_root),
        "dataset_id": args.dataset_id,
        "aero_checkpoint": str(aero_ckpt),
        "checkpoint_sha256": sha256_file(aero_ckpt),
        "cost_configuration": {"configuration": configuration_snapshot()},
        "vertical_goal_weight": float(args.vertical_goal_weight),
        "flow_target": settings,
        "splits": {"train": train_summary, "val": val_summary},
        "diagnostics": diag_info,
        "train_index_sha256": sha256_file(out_dir / "train_index.json"),
        "val_index_sha256": sha256_file(out_dir / "val_index.json"),
        "environment_counts": {
            "train": dict(sorted(Counter(r["environment_id"] for r in train_rows).items())),
            "val": dict(sorted(Counter(r["environment_id"] for r in val_rows).items())),
        },
    }
    atomic_write_json(out_dir / "manifest.json", {
        "format": "aero-sequence-target-v2-v1",
        "dataset_id": args.dataset_id,
        "sequence_dataset_dir": str(seq_root),
        "splits": {"train": train_summary, "val": val_summary},
    })
    atomic_write_yaml(out_dir / "metadata.yaml", metadata)
    print(f"[DONE] Wrote Route A sequence Target V2 cache to {out_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
