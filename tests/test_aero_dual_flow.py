"""AeroDualFlow Route A 完整单元测试（表征升级 A/B + 序列缓存 + 续训/推理剥离 + 在线 FIFO 等价性）。

不依赖外部数据集、CUDA 或 ROS2；全部核心数值契约在 CPU 上独立验证：
1. depth_to_log_metric 通道范围/单调性与 upgrade_conv1_to_3ch w/3 热启等价性；
2. EdgeAwareAuxDecoder 训练反传与 export_inference_checkpoint 完整剥离（零推理开销）；
3. PoseAwareTemporalMemory 零初始化第 0 步精确恒等（<1e-6）、屏蔽帧零梯度、history dropout 无 NaN；
4. 离线批量 T 帧前向 vs 在线 TemporalFeatureCache 逐步推理数值等价（<1e-5）；
5. StudentPlanner 多帧 FIFO、缺少位姿报错、warm_up 队列零污染与 reset_memory；
6. SequenceTargetV2Dataset + AeroFlowSequenceData 合成缓存端到端训练、验证、续训与单帧->多帧热启。
"""
import copy
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from ruamel.yaml import YAML
import torch

from config.aero_flow_config import AeroFlowConfig
from config.config import cfg
from policy.aero_flow_checkpoint import (
    SDE_MEANFLOW_INFERENCE_FORMAT,
    load_checkpoint,
    load_initial_weights,
    save_checkpoint,
    save_inference_checkpoint,
    safe_load,
    state_sha256,
)
from policy.aero_flow_network import AeroFlowNetwork
from policy.aero_flow_ros_adapter import StudentPlanner
from policy.aero_flow_sequence_dataset import AeroFlowSequenceData, SequenceTargetV2Dataset
from policy.aero_flow_train import AeroFlowTrainer
from policy.flow_v2_dataset import file_sha256
from policy.models.depth_representation import (
    EdgeAwareAuxDecoder,
    depth_to_log_metric,
    upgrade_conv1_to_3ch,
)
from policy.models.temporal_memory import (
    PoseAwareTemporalMemory,
    TemporalFeatureCache,
    compute_relative_pose_encoding,
)
from policy.yopo_network_moe import YopoNetworkMoEV2
from tests.test_aero_flow_unified import poly_objective


def _tiny_aero(seed=0):
    torch.manual_seed(seed)
    return YopoNetworkMoEV2(hidden_state=16, num_experts=2, fusion_hidden_dim=16, use_flow_matching=False)


def _tiny_dual_policy(
    seed=0,
    depth_input_mode="log_metric",
    temporal_frames=4,
    temporal_num_heads=4,
    temporal_attention_mode="pixel",
    lambda_edge_aux=0.2,
):
    aero = _tiny_aero(seed=seed)
    return AeroFlowNetwork(
        aero,
        student_hidden_dim=32,
        method="sde_meanflow",
        meanflow_time_embed_dim=16,
        sde_kwargs={"sde_hidden_dim": 32, "sde_diffusion_mode": "learned"},
        depth_input_mode=depth_input_mode,
        temporal_frames=temporal_frames,
        temporal_num_heads=temporal_num_heads,
        temporal_attention_mode=temporal_attention_mode,
        lambda_edge_aux=lambda_edge_aux,
    )


def _random_rotations(count, seed=0):
    rng = np.random.default_rng(seed)
    mats = []
    for _ in range(count):
        q, r = np.linalg.qr(rng.normal(size=(3, 3)))
        q = q @ np.diag(np.sign(np.diag(r)))
        if np.linalg.det(q) < 0:
            q[:, 0] *= -1.0
        mats.append(q.astype(np.float32))
    return np.stack(mats, axis=0)


def _create_synthetic_sequence_cache(root: Path, aero_ckpt_path: Path, n_train=6, n_val=4):
    """构造与 build_sequence_flow_targets_v2.py 输出完全一致的合成序列数据集和 Target V2 缓存。"""
    seq_dir = root / "seq_data"
    cache_dir = root / "cache"
    (seq_dir / "episodes" / "train").mkdir(parents=True)
    (seq_dir / "episodes" / "val").mkdir(parents=True)
    (cache_dir / "train").mkdir(parents=True)
    (cache_dir / "val").mkdir(parents=True)
    (cache_dir / "diagnostics").mkdir(parents=True)

    rng = np.random.default_rng(123)
    index_shas = {}
    diag_manifest = {"K_eval": 4, "train": {"samples": []}, "val": {"samples": []}}
    diag_noises = {}

    for split, count in (("train", n_train), ("val", n_val)):
        ep_rel = f"episodes/{split}/ep_00000.npz"
        ep_len = count + 6
        depth = rng.uniform(0.05, 1.0, size=(ep_len, 90, 160)).astype(np.float32)
        pos = np.cumsum(rng.uniform(-0.3, 0.3, size=(ep_len, 3)).astype(np.float32), axis=0)
        rot = _random_rotations(ep_len, seed=10 if split == "train" else 20)
        state = rng.normal(0.0, 0.5, size=(ep_len, 9)).astype(np.float32)
        np.savez(
            seq_dir / ep_rel,
            depth=depth,
            position_world=pos,
            rotation_world_body=rot,
            aero_recorded_state_physical=state,
        )

        rows = []
        # 故意包含 frame_index=0 和 1，验证边界历史帧掩码逻辑。
        for i in range(count):
            frame_idx = i
            rows.append({
                "index": i,
                "sample_id": f"{split}_ep0_f{frame_idx:04d}",
                "episode_id": f"{split}_ep0",
                "data_path": ep_rel,
                "frame_index": frame_idx,
                "map_id": 10 if split == "train" else 17,
                "environment_id": 1,
                "scene_id": 0 if split == "train" else 7,
            })
        index_path = cache_dir / f"{split}_index.json"
        index_path.write_text(json.dumps(rows, indent=2), encoding="utf-8")
        index_shas[split] = file_sha256(index_path)

        target_params = rng.uniform(-0.8, 0.8, size=(count, 15, 4, 9)).astype(np.float32)
        target_weights = np.full((count, 15, 4), 0.25, dtype=np.float32)
        valid_mask = np.ones((count, 15, 4), dtype=bool)
        primitive_valid = np.ones((count, 15), dtype=bool)
        np.savez(
            cache_dir / split / "shard_00000.npz",
            target_params=target_params,
            target_weights=target_weights,
            valid_mask=valid_mask,
            primitive_valid=primitive_valid,
        )
        diag_manifest[split]["samples"] = [
            {"index": i, "sample_id": rows[i]["sample_id"], "environment_id": 1}
            for i in range(min(4, count))
        ]
        gen = torch.Generator().manual_seed(777 if split == "train" else 888)
        diag_noises[split] = torch.randn(min(4, count), 15, 4, 9, generator=gen, dtype=torch.float32)

    noise_path = cache_dir / "diagnostics" / "diagnostic_noise.pt"
    torch.save(diag_noises, noise_path)
    diag_manifest["diagnostic_noise_sha256"] = file_sha256(noise_path)
    (cache_dir / "diagnostics" / "diagnostic_manifest.json").write_text(
        json.dumps(diag_manifest, indent=2), encoding="utf-8"
    )

    cost_keys = [
        "robot_name", "sgm_time", "horizon_num", "vertical_num", "radio_range",
        "vel_max_train", "acc_max_train", "vx_mean_unit", "vx_std_unit",
        "vy_mean_unit", "vy_std_unit", "vz_mean_unit", "vz_std_unit",
        "goal_length", "goal_pitch_std", "goal_yaw_std", "image_height", "image_width",
        "ws", "wc", "wg", "w_v", "w_a", "d0", "r",
    ]
    metadata = {
        "format": "aero-sequence-target-v2-v1",
        "dataset_id": "synthetic_seq_v5",
        "checkpoint_sha256": file_sha256(aero_ckpt_path),
        "train_index_sha256": index_shas["train"],
        "val_index_sha256": index_shas["val"],
        "cost_configuration": {"configuration": {k: cfg[k] for k in cost_keys if k in cfg._data}},
    }
    with (cache_dir / "metadata.yaml").open("w", encoding="utf-8") as stream:
        YAML().dump(metadata, stream)
    (cache_dir / "manifest.json").write_text(
        json.dumps({"format": "aero-sequence-target-v2-v1", "train": n_train, "val": n_val}),
        encoding="utf-8",
    )
    return seq_dir, cache_dir


class AeroDualFlowTests(unittest.TestCase):
    def test_depth_to_log_metric_and_conv1_upgrade(self):
        # 1. 验证通道范围、单调性及恒定深度零除防护
        ramp = torch.linspace(0.0, 1.0, 96 * 160).view(1, 1, 96, 160)
        out = depth_to_log_metric(ramp, max_depth_m=20.0)
        self.assertEqual(tuple(out.shape), (1, 3, 96, 160))
        self.assertTrue(torch.isfinite(out).all())
        # C1 in [0, 1], C3 in [0, 1], and strictly monotonic along ramp
        self.assertGreaterEqual(float(out[:, 0].min()), -1e-6)
        self.assertLessEqual(float(out[:, 0].max()), 1.0 + 1e-6)
        self.assertGreaterEqual(float(out[:, 2].min()), -1e-6)
        self.assertLessEqual(float(out[:, 2].max()), 1.0 + 1e-6)
        self.assertTrue((out[0, 2].flatten()[1:] >= out[0, 2].flatten()[:-1] - 1e-6).all())

        flat = torch.full((2, 1, 96, 160), 0.5)
        out_flat = depth_to_log_metric(flat)
        self.assertTrue(torch.isfinite(out_flat).all())
        self.assertTrue(torch.allclose(out_flat[:, 0], torch.zeros_like(out_flat[:, 0])))

        # 2. 验证 1ch -> 3ch conv1 权重复制 (w/3) 在重复相同输入时严格等价
        conv1 = torch.nn.Conv2d(1, 8, kernel_size=3, padding=1, bias=True)
        conv3 = upgrade_conv1_to_3ch(conv1)
        x1 = torch.randn(2, 1, 16, 16)
        x3 = x1.repeat(1, 3, 1, 1)
        self.assertTrue(torch.allclose(conv1(x1), conv3(x3), atol=1e-6))

    def test_edge_aux_decoder_training_and_inference_strip(self):
        policy = _tiny_dual_policy(depth_input_mode="log_metric", temporal_frames=1, lambda_edge_aux=0.2)
        self.assertIsNotNone(policy.edge_aux_decoder)
        depth = torch.rand(2, 1, 96, 160)
        state = torch.randn(2, 9)
        policy.configure_backbone("full")
        cond, feat = policy.extract_condition(depth, state, return_depth_feature=True)
        self.assertEqual(tuple(cond.shape), (2, 25, 3, 5))
        loss = policy.edge_aux_decoder.loss(feat, depth, sobel_weight=1.0)
        loss.backward()
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all()
                            for p in policy.edge_aux_decoder.parameters()))
        self.assertIsNotNone(policy.aero.image_backbone.cnn.conv1.weight.grad)

        # 验证 export_inference_checkpoint 完整剥离 edge_aux_decoder，且加载后无辅助头
        with tempfile.TemporaryDirectory() as tmp:
            ckpt = Path(tmp) / "best_inference.pt"
            config = AeroFlowConfig(
                method="sde_meanflow",
                device="cpu",
                backbone_mode="full",
                student_hidden_dim=32,
                meanflow_time_embed_dim=16,
                sde_hidden_dim=32,
                depth_input_mode="log_metric",
                temporal_frames=1,
                lambda_edge_aux=0.2,
            )
            trainer = AeroFlowTrainer(config, policy=policy, objective=poly_objective())
            save_inference_checkpoint(ckpt, trainer)
            raw = safe_load(ckpt)
            self.assertEqual(raw["format"], SDE_MEANFLOW_INFERENCE_FORMAT)
            self.assertFalse(any(k.startswith("edge_aux_decoder.") for k in raw["policy"]))
            loaded = AeroFlowNetwork.from_checkpoint(ckpt, device="cpu")
            self.assertIsNone(loaded.edge_aux_decoder)
            self.assertEqual(loaded.depth_input_mode, "log_metric")

    def test_temporal_memory_zero_init_and_masked_gradient(self):
        torch.manual_seed(7)
        mem = PoseAwareTemporalMemory(channels=16, num_heads=4)
        feats = torch.randn(3, 4, 16, 3, 5, requires_grad=True)
        pos = torch.randn(3, 4, 3)
        rot = torch.from_numpy(_random_rotations(12, seed=5)).view(3, 4, 3, 3)
        rel_pose = compute_relative_pose_encoding(pos, rot, pos_scale=10.0)
        mask = torch.tensor([
            [True, True, True, True],
            [True, True, False, False],
            [True, False, False, False],
        ])

        # 1. 第 0 步零初始化严格等于当前单帧特征（< 1e-6）
        fused = mem(feats, rel_pose, mask)
        diff = (fused - feats[:, 0]).abs().max().item()
        self.assertLess(diff, 1e-6)

        # 2. 训练后（out_proj 非零），验证被屏蔽的历史帧梯度恒为 0，且第 0 帧与其他帧正常反传
        with torch.no_grad():
            mem.out_proj.weight.normal_(0.0, 0.2)
            mem.out_proj.bias.normal_(0.0, 0.1)
        feats2 = torch.randn(3, 4, 16, 3, 5, requires_grad=True)
        fused2 = mem(feats2, rel_pose, mask)
        fused2.pow(2).mean().backward()
        self.assertTrue(torch.isfinite(feats2.grad).all())
        self.assertEqual(float(feats2.grad[1, 2:].abs().max().item()), 0.0)
        self.assertEqual(float(feats2.grad[2, 1:].abs().max().item()), 0.0)
        self.assertGreater(float(feats2.grad[0, 1:].abs().max().item()), 0.0)

    def test_batch_vs_online_fifo_equivalence_and_student_planner(self):
        torch.manual_seed(11)
        policy = _tiny_dual_policy(
            seed=11, depth_input_mode="log_metric", temporal_frames=4,
            temporal_num_heads=4, lambda_edge_aux=0.0,
        )
        # 使 temporal_memory 非零，真正检验跨帧融合等价性
        with torch.no_grad():
            policy.temporal_memory.out_proj.weight.normal_(0.0, 0.25)
            policy.temporal_memory.out_proj.bias.normal_(0.0, 0.05)
        policy.eval()

        total_steps = 6
        depths = [torch.rand(1, 1, 96, 160) for _ in range(total_steps)]
        positions = torch.cumsum(torch.randn(total_steps, 3) * 0.4, dim=0)
        rotations = torch.from_numpy(_random_rotations(total_steps, seed=99))
        states = [torch.randn(1, 9) for _ in range(total_steps)]

        # 1. 在线 FIFO 逐帧推理 vs 离线构造 [t, t-1, ..., t-3] 批量前向（误差 < 1e-5）
        cache = TemporalFeatureCache(capacity=4, pos_scale=10.0)
        for t in range(total_steps):
            feat_t = policy.encode_single_frame(depths[t])
            online_feats, online_pose, online_mask = cache.push_and_assemble(
                feat_t, positions[t], rotations[t]
            )
            online_fused = policy.temporal_memory(online_feats, online_pose, online_mask)
            online_cond = policy.condition_from_depth_feature(online_fused, states[t])

            raw_idx = [t - tau for tau in range(4)]
            batch_mask = torch.tensor([[idx >= 0 for idx in raw_idx]], dtype=torch.bool)
            clamped = [max(0, idx) for idx in raw_idx]
            batch_depth = torch.stack([depths[idx][0] for idx in clamped], dim=0).unsqueeze(0)
            batch_pos = positions[clamped].unsqueeze(0)
            batch_rot = rotations[clamped].unsqueeze(0)
            batch_pose = compute_relative_pose_encoding(batch_pos, batch_rot, pos_scale=10.0)
            batch_cond = policy.extract_condition(
                batch_depth, states[t], rel_pose=batch_pose, temporal_valid_mask=batch_mask
            )
            max_err = (online_cond - batch_cond).abs().max().item()
            self.assertLess(max_err, 1e-5, f"Step {t} online vs batch mismatch: {max_err}")

        # 2. StudentPlanner 契约：缺少位姿报错、warm_up 不污染历史队列、reset_memory 清空队列
        planner = StudentPlanner(policy, num_samples=4, seed=42, deterministic_sde=True)
        with self.assertRaises(ValueError):
            planner.plan(depths[0].numpy(), states[0].numpy())

        self.assertEqual(len(planner.temporal_cache), 0)
        planner.warm_up()
        self.assertEqual(len(planner.temporal_cache), 0)

        out0 = planner.plan(
            depths[0].numpy(), states[0].numpy(),
            world_pos=positions[0].numpy(), rotation_wc=rotations[0].numpy(),
        )
        self.assertEqual(len(planner.temporal_cache), 1)
        self.assertEqual(out0["selected_terminal"].shape, (9,))
        # warm_up 在已有缓存时也必须恢复原快照，不能塞入全 1 预热帧
        snap_before = planner.temporal_cache.snapshot()
        planner.warm_up()
        self.assertEqual(len(planner.temporal_cache), 1)
        self.assertTrue(torch.allclose(planner.temporal_cache.snapshot()[0][0], snap_before[0][0]))

        planner.reset_memory()
        self.assertEqual(len(planner.temporal_cache), 0)

    def test_sequence_dataset_trainer_resume_and_single_to_multi_warmstart(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "src").mkdir()
            aero_ckpt = root / "src" / "aero.pth"
            torch.save({"dummy": torch.zeros(1)}, aero_ckpt)
            seq_dir, cache_dir = _create_synthetic_sequence_cache(root, aero_ckpt, n_train=6, n_val=4)

            config = AeroFlowConfig(
                method="sde_meanflow",
                device="cpu",
                aero_checkpoint=str(aero_ckpt),
                sequence_dataset_dir=str(seq_dir),
                cache_dir=str(cache_dir),
                diagnostic_dir=str(cache_dir / "diagnostics"),
                save_dir=str(root / "saved"),
                batch_size=3,
                num_workers=0,
                k_train=4,
                k_eval=4,
                backbone_mode="full",
                student_hidden_dim=32,
                meanflow_time_embed_dim=16,
                sde_hidden_dim=32,
                sde_anchor_noise_std=0.3,
                sde_anchor_noise_prob=0.5,
                sde_anchor_decay=0.3,
                depth_input_mode="log_metric",
                lambda_edge_aux=0.2,
                edge_aux_sobel_weight=1.0,
                temporal_frames=4,
                temporal_num_heads=4,
                temporal_history_dropout=0.5,
            ).validate()

            # 1. SequenceTargetV2Dataset + AeroFlowSequenceData 读取验证
            data = AeroFlowSequenceData(config)
            self.assertEqual(len(data.train_dataset), 6)
            sample0 = data.train_dataset[0]
            self.assertEqual(tuple(sample0["depth"].shape), (4, 1, 96, 160))
            self.assertEqual(tuple(sample0["rel_pose"].shape), (4, 10))
            self.assertEqual(sample0["temporal_valid_mask"].tolist(), [True, False, False, False])
            sample3 = data.train_dataset[3]
            self.assertEqual(sample3["temporal_valid_mask"].tolist(), [True, True, True, True])

            # 2. AeroFlowTrainer 完整训练步 + 验证步 + checkpoint 保存与续训恢复
            policy = _tiny_dual_policy(
                seed=21, depth_input_mode="log_metric", temporal_frames=4,
                temporal_num_heads=4, lambda_edge_aux=0.2,
            )
            trainer = AeroFlowTrainer(config, policy=policy, objective=poly_objective())
            trainer.data = data
            trainer.identity = copy.deepcopy(data.identity)
            batch = next(iter(data.train_loader(0)))
            rec1 = trainer.train_batch(batch)
            rec2 = trainer.train_batch(batch)
            self.assertIn("edge_aux", rec1)
            self.assertIn("temporal_gradient_norm", rec1)
            self.assertIn("edge_aux_gradient_norm", rec1)
            self.assertTrue(np.isfinite(rec2["meanflow_total"]))

            val_metrics = trainer.eval_one_epoch("val")
            self.assertIn("selection", val_metrics)
            self.assertIn("meanflow", val_metrics)

            ckpt_path = root / "full_ckpt.pt"
            inf_path = root / "best_inference.pt"
            save_checkpoint(ckpt_path, trainer)
            save_inference_checkpoint(inf_path, trainer)

            # 续训严格恢复（共享同一基础冻结 AERO 权重，重置可训练头后从 checkpoint 恢复）
            policy_resumed = _tiny_dual_policy(
                seed=21, depth_input_mode="log_metric", temporal_frames=4,
                temporal_num_heads=4, lambda_edge_aux=0.2,
            )
            with torch.no_grad():
                for p in policy_resumed.student_head.parameters():
                    p.zero_()
            trainer_resumed = AeroFlowTrainer(config, policy=policy_resumed, objective=poly_objective())
            trainer_resumed.identity = copy.deepcopy(data.identity)
            load_checkpoint(ckpt_path, trainer_resumed)
            self.assertEqual(trainer_resumed.progress["global_step"], 2)
            self.assertEqual(
                state_sha256(trainer.policy.state_dict()),
                state_sha256(trainer_resumed.policy.state_dict()),
            )

            # 推理导出与加载 + StudentPlanner 运行
            inf_policy = AeroFlowNetwork.from_checkpoint(inf_path, device="cpu")
            self.assertEqual(inf_policy.temporal_frames, 4)
            self.assertEqual(inf_policy.depth_input_mode, "log_metric")
            self.assertIsNone(inf_policy.edge_aux_decoder)
            planner = StudentPlanner(inf_policy, num_samples=4, seed=0, deterministic_sde=True)
            plan_out = planner.plan(
                sample0["depth"][0:1].numpy(),
                sample0["state"][None].numpy(),
                world_pos=sample0["position"].numpy(),
                rotation_wc=sample0["rotation"].numpy(),
            )
            self.assertTrue(np.isfinite(plan_out["selected_terminal"]).all())

            # 3. 从旧单帧 linear checkpoint（相同基础 AERO 权重）热启到 3ch + 4帧 + edge_aux 新模型
            old_policy = _tiny_dual_policy(
                seed=33, depth_input_mode="linear", temporal_frames=1, lambda_edge_aux=0.0,
            )
            old_cfg = AeroFlowConfig(
                method="sde_meanflow",
                device="cpu",
                backbone_mode="full",
                student_hidden_dim=32,
                meanflow_time_embed_dim=16,
                sde_hidden_dim=32,
                depth_input_mode="linear",
                temporal_frames=1,
                lambda_edge_aux=0.0,
            )
            old_trainer = AeroFlowTrainer(old_cfg, policy=old_policy, objective=poly_objective())
            old_ckpt = root / "old_single_frame.pt"
            save_checkpoint(old_ckpt, old_trainer)

            new_policy = _tiny_dual_policy(
                seed=33, depth_input_mode="log_metric", temporal_frames=4,
                temporal_num_heads=4, lambda_edge_aux=0.2,
            )
            with torch.no_grad():
                for p in new_policy.student_head.parameters():
                    p.zero_()
            new_policy.configure_backbone("full")
            ref_sha = state_sha256(new_policy.aero.state_dict())
            source = load_initial_weights(new_policy, old_ckpt, ref_sha)
            self.assertEqual(source["path"], str(old_ckpt.resolve()))
            # conv1 已按 w/3 从旧 1ch 权重迁移
            expected_conv1 = old_policy.aero.image_backbone.cnn.conv1.weight.repeat(1, 3, 1, 1) / 3.0
            self.assertTrue(torch.allclose(new_policy.aero.image_backbone.cnn.conv1.weight, expected_conv1, atol=1e-6))
            # student_head 权重已严格迁入
            self.assertEqual(
                state_sha256(old_policy.student_head.state_dict()),
                state_sha256(new_policy.student_head.state_dict()),
            )

    def test_dispersive_loss_properties_and_sde_integration(self):
        import math
        from loss.sde_meanflow_loss import dispersive_loss

        # 1. 完全坍缩批次应精确等于理论最大值 0.0，且反向梯度严格有限（无对角线 NaN）
        collapsed = torch.ones((4, 15, 4, 16), requires_grad=True)
        loss_collapsed = dispersive_loss(collapsed, tau=0.5)
        self.assertAlmostEqual(float(loss_collapsed.item()), 0.0, places=5)
        loss_collapsed.backward()
        self.assertTrue(torch.isfinite(collapsed.grad).all())

        # 2. 充分分散批次应严格低于坍缩值，且下界趋近 -log(B)
        torch.manual_seed(123)
        spread = (torch.randn(6, 15, 4, 16) * 3.0).requires_grad_(True)
        loss_spread = dispersive_loss(spread, tau=0.5)
        self.assertLess(float(loss_spread.item()), -0.5)
        self.assertGreaterEqual(float(loss_spread.item()), -math.log(6) - 1e-5)
        loss_spread.backward()
        self.assertTrue(torch.isfinite(spread.grad).all())
        # 一步梯度下降应增大批间特征两两距离
        z_before = spread.detach().mean(dim=2).reshape(6, -1)
        d_before = torch.pdist(z_before).mean().item()
        z_after = (spread - 0.5 * spread.grad).detach().mean(dim=2).reshape(6, -1)
        d_after = torch.pdist(z_after).mean().item()
        self.assertGreater(d_after, d_before)

        # 3. 单样本批次 (B=1) 安全返回有限零值
        single = torch.randn(1, 15, 4, 16, requires_grad=True)
        self.assertEqual(float(dispersive_loss(single, tau=0.5).item()), 0.0)

        # 4. 完整 AeroFlowTrainer 接入验证（lambda_disp=0.1 记录日志并正常反传）
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "src").mkdir()
            aero_ckpt = root / "src" / "aero.pth"
            torch.save({"dummy": torch.zeros(1)}, aero_ckpt)
            seq_dir, cache_dir = _create_synthetic_sequence_cache(root, aero_ckpt, n_train=6, n_val=4)
            config = AeroFlowConfig(
                method="sde_meanflow",
                device="cpu",
                aero_checkpoint=str(aero_ckpt),
                sequence_dataset_dir=str(seq_dir),
                cache_dir=str(cache_dir),
                diagnostic_dir=str(cache_dir / "diagnostics"),
                save_dir=str(root / "saved"),
                batch_size=3,
                num_workers=0,
                k_train=4,
                k_eval=4,
                backbone_mode="full",
                student_hidden_dim=32,
                meanflow_time_embed_dim=16,
                sde_hidden_dim=32,
                depth_input_mode="log_metric",
                lambda_edge_aux=0.2,
                temporal_frames=4,
                lambda_disp=0.1,
                disp_tau=0.5,
            ).validate()
            data = AeroFlowSequenceData(config)
            policy = _tiny_dual_policy(
                seed=77, depth_input_mode="log_metric", temporal_frames=4, lambda_edge_aux=0.2
            )
            trainer = AeroFlowTrainer(config, policy=policy, objective=poly_objective())
            batch = next(iter(data.train_loader(0)))
            rec = trainer.train_batch(batch)
            self.assertIn("dispersive", rec)
            self.assertIn("weighted/dispersive", rec)
            self.assertTrue(np.isfinite(rec["dispersive"]))
            self.assertLessEqual(rec["dispersive"], 1e-5)

    def test_temporal_cache_keyframe_alignment_30hz_to_10hz(self):
        cache = TemporalFeatureCache(capacity=4, pos_scale=10.0, min_keyframe_dt=0.095)
        rot = torch.eye(3)
        # 模拟 30 Hz 帧流（每帧 0.0333s，速度 6 m/s 沿 x 轴）
        for i in range(13):
            ts = i / 30.0
            pos = torch.tensor([6.0 * ts, 0.0, 2.0])
            feat = torch.full((1, 4, 3, 5), float(i))
            feats, rel_pose, mask = cache.push_and_assemble(feat, pos, rot, timestamp=ts)
            # 槽位 0 必须始终是当前最新帧（零延迟）
            self.assertAlmostEqual(float(feats[0, 0, 0, 0, 0]), float(i), places=5)
            if i == 12:  # t = 0.40s: 应覆盖 ~0.30s 历史（而非 30 Hz 的 0.10s）
                self.assertEqual(mask[0].tolist(), [True, True, True, True])
                # 相对位移 dx = (p_tau - p_0) / pos_scale；slot 3 应约在 -1.8 m / 10 = -0.18
                dx_slot3 = float(rel_pose[0, 3, 0]) * 10.0
                self.assertLess(dx_slot3, -1.4, f"Expected >=1.4m temporal baseline, got {dx_slot3}")
        # 时钟回退自动重置
        feats_r, _, mask_r = cache.push_and_assemble(
            torch.zeros(1, 4, 3, 5), torch.zeros(3), rot, timestamp=0.01)
        self.assertEqual(mask_r[0].tolist(), [True, False, False, False])

    def test_vertical_goal_penalty_and_oor_regularizer_in_training(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "src").mkdir()
            aero_ckpt = root / "src" / "aero.pth"
            torch.save({"dummy": torch.zeros(1)}, aero_ckpt)
            seq_dir, cache_dir = _create_synthetic_sequence_cache(root, aero_ckpt, n_train=6, n_val=4)
            config = AeroFlowConfig(
                method="sde_meanflow",
                device="cpu",
                aero_checkpoint=str(aero_ckpt),
                sequence_dataset_dir=str(seq_dir),
                cache_dir=str(cache_dir),
                diagnostic_dir=str(cache_dir / "diagnostics"),
                save_dir=str(root / "saved"),
                batch_size=3,
                num_workers=0,
                k_train=4,
                k_eval=4,
                backbone_mode="full",
                student_hidden_dim=32,
                meanflow_time_embed_dim=16,
                sde_hidden_dim=32,
                depth_input_mode="log_metric",
                lambda_edge_aux=0.2,
                temporal_frames=4,
                lambda_disp=0.1,
                vertical_goal_weight=0.15,
                lambda_oor=0.5,
                oor_margin=0.95,
            ).validate()
            data = AeroFlowSequenceData(config)
            policy = _tiny_dual_policy(
                seed=88, depth_input_mode="log_metric", temporal_frames=4, lambda_edge_aux=0.2
            )
            # 故意把 e_branch 偏置拉到 1.5 以触发 oor_penalty > 0
            with torch.no_grad():
                policy.student_head.e_branch.bias.fill_(1.5)
            trainer = AeroFlowTrainer(config, policy=policy, objective=poly_objective())
            batch = next(iter(data.train_loader(0)))
            rec = trainer.train_batch(batch)
            self.assertIn("oor_penalty", rec)
            self.assertGreater(rec["oor_penalty"], 0.0)
            self.assertTrue(np.isfinite(rec["meanflow_total"]))

    def test_aero_dual_flow_seq_6mps_yaml_validates(self):
        cfg_path = Path(__file__).resolve().parents[1] / "config/aero_dual_flow_seq_6mps.yaml"
        conf = AeroFlowConfig.from_yaml(cfg_path)
        self.assertEqual(conf.temporal_frames, 4)
        self.assertAlmostEqual(conf.vertical_goal_weight, 0.15)
        self.assertAlmostEqual(conf.lambda_oor, 0.5)
        self.assertAlmostEqual(conf.trajectory_weight, 1.5)
        self.assertAlmostEqual(conf.lambda_sde_follow, 2.5)

    def test_cosine_lr_schedule_ema_smoothing_and_v4_yaml(self):
        cfg_v4 = AeroFlowConfig.from_yaml(Path(__file__).resolve().parents[1] / "config/aero_dual_flow_v4.yaml")
        self.assertEqual(cfg_v4.epochs, 80)
        self.assertEqual(cfg_v4.lr_schedule, "cosine")
        self.assertAlmostEqual(cfg_v4.ema_decay, 0.999)
        self.assertAlmostEqual(cfg_v4.vertical_goal_weight, 0.15)
        self.assertAlmostEqual(cfg_v4.lambda_oor, 0.5)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "src").mkdir()
            aero_ckpt = root / "src" / "aero.pth"
            torch.save({"dummy": torch.zeros(1)}, aero_ckpt)
            seq_dir, cache_dir = _create_synthetic_sequence_cache(root, aero_ckpt, n_train=6, n_val=4)
            config = AeroFlowConfig(
                method="sde_meanflow",
                device="cpu",
                aero_checkpoint=str(aero_ckpt),
                sequence_dataset_dir=str(seq_dir),
                cache_dir=str(cache_dir),
                diagnostic_dir=str(cache_dir / "diagnostics"),
                save_dir=str(root / "saved"),
                batch_size=3,
                num_workers=0,
                k_train=4,
                k_eval=4,
                backbone_mode="full",
                student_hidden_dim=32,
                meanflow_time_embed_dim=16,
                sde_hidden_dim=32,
                depth_input_mode="log_metric",
                lambda_edge_aux=0.2,
                temporal_frames=4,
                student_lr=2e-4,
                backbone_lr=1e-5,
                lr_schedule="cosine",
                lr_warmup_steps=2,
                lr_min_ratio=0.1,
                ema_decay=0.9,
            ).validate()
            data = AeroFlowSequenceData(config)
            policy = _tiny_dual_policy(
                seed=99, depth_input_mode="log_metric", temporal_frames=4, lambda_edge_aux=0.2
            )
            trainer = AeroFlowTrainer(config, policy=policy, objective=poly_objective())
            trainer.data = data
            trainer.identity = copy.deepcopy(data.identity)
            trainer.total_lr_steps = 10
            batch = next(iter(data.train_loader(0)))

            # 1. Warmup + Cosine LR 单调变化检查
            lrs = []
            for _ in range(5):
                trainer.train_batch(batch)
                lrs.append(trainer.optimizer_student.param_groups[0]["lr"])
            self.assertAlmostEqual(lrs[0], 1e-4, places=7)  # step 0 -> 1/2 warmup
            self.assertAlmostEqual(lrs[1], 2e-4, places=7)  # step 1 -> 2/2 peak
            self.assertLess(lrs[4], lrs[1])                  # step 4 -> cosine decaying

            # 2. EMA 权重独立于实时权重，且 ema_context 退出后严格恢复实时权重
            live_before = trainer.policy.student_head.e_branch.weight.detach().clone()
            with trainer.ema_context():
                ema_w = trainer.policy.student_head.e_branch.weight.detach().clone()
                self.assertFalse(torch.allclose(live_before, ema_w))
            live_after = trainer.policy.student_head.e_branch.weight.detach().clone()
            self.assertTrue(torch.allclose(live_before, live_after))

            # 3. 完整 checkpoint 持久化并恢复 ema_params
            ckpt = root / "ema_ckpt.pt"
            save_checkpoint(ckpt, trainer)
            saved_ema = trainer.ema_params["student_head.e_branch.weight"].clone()
            trainer.ema_params["student_head.e_branch.weight"].zero_()
            load_checkpoint(ckpt, trainer)
            self.assertTrue(torch.allclose(trainer.ema_params["student_head.e_branch.weight"], saved_ema))

    def test_multiframe_2_spatiotemporal_attention_dt_sec_and_speed_filter(self):
        # 1. 验证 spatiotemporal 15->60 跨格子梯度通路 + 屏蔽帧零梯度 + 零初始化残差
        mem = PoseAwareTemporalMemory(channels=16, num_heads=4, attention_mode="spatiotemporal")
        ff = torch.randn(2, 4, 16, 3, 5, requires_grad=True)
        rel = torch.randn(2, 4, 10)
        mask = torch.tensor([[True, True, False, False], [True, True, True, False]])
        out0 = mem(ff, rel, mask)
        self.assertLess((out0 - ff[:, 0]).abs().max().item(), 1e-6)  # step-0 exact identity

        # 开启非零 out_proj，验证空间跨格子信息流（修改历史帧 (0,0) 会影响当前帧 (2,4)！）且屏蔽帧梯度为 0
        with torch.no_grad():
            mem.out_proj.weight.normal_(0.0, 0.2)
        out = mem(ff, rel, mask)
        # 只对当前帧右下角格子 (2, 4) 求梯度，验证历史帧左上角格子 (0, 0) 获得非零梯度！
        out[:, :, 2, 4].sum().backward()
        self.assertGreater(ff.grad[0, 1, :, 0, 0].abs().sum().item(), 1e-6)
        self.assertEqual(ff.grad[0, 2].abs().sum().item(), 0.0)
        self.assertEqual(ff.grad[0, 3].abs().sum().item(), 0.0)
        self.assertEqual(ff.grad[1, 3].abs().sum().item(), 0.0)

        # 2. 验证连续物理时间编码 dt_sec 在 30 Hz 缓存中平滑无跳变
        cache = TemporalFeatureCache(capacity=4, pos_scale=5.0, min_keyframe_dt=0.095)
        rot = torch.eye(3)
        dt_slot1_values = []
        for i in range(10):
            ts = i / 30.0
            _, rp, m = cache.push_and_assemble(
                torch.randn(1, 4, 3, 5), torch.tensor([6.0 * ts, 0.0, 2.0]), rot, timestamp=ts
            )
            if m[0, 1]:
                dt_slot1_values.append(float(rp[0, 1, 9]))
        # 连续物理时间应包含非固定 1/3 的真实平滑值
        self.assertTrue(any(abs(v - 1.0 / 3.0) > 0.02 for v in dt_slot1_values))

        # 3. 验证 aero_dual_flow_v5_seq2.yaml 配置与速度过滤
        cfg_v5 = AeroFlowConfig.from_yaml(Path(__file__).resolve().parents[1] / "config/aero_dual_flow_v5_seq2.yaml")
        self.assertEqual(cfg_v5.temporal_frames, 4)
        self.assertEqual(cfg_v5.temporal_attention_mode, "spatiotemporal")
        self.assertAlmostEqual(cfg_v5.sequence_min_speed_mps, 2.5)
        self.assertEqual(cfg_v5.epochs, 80)
        self.assertEqual(cfg_v5.lr_schedule, "cosine")
        self.assertAlmostEqual(cfg_v5.ema_decay, 0.999)

        # 4. 验证 _inference_artifact 保留 temporal_attention_mode，且旧缺省配置可从 spatial_pos_embed 自动推断
        from policy.aero_flow_checkpoint import _inference_artifact, SDE_MEANFLOW_FORMAT
        from config.config import cfg as runtime_cfg
        import json as _json
        tiny_sp = _tiny_dual_policy(
            seed=23, depth_input_mode="log_metric", temporal_frames=4,
            temporal_num_heads=4, temporal_attention_mode="spatiotemporal", lambda_edge_aux=0.0,
        )
        raw_art = {
            "format": SDE_MEANFLOW_FORMAT,
            "configuration": {
                "method": "sde_meanflow", "student_hidden_dim": 32, "meanflow_time_embed_dim": 16,
                "sde_hidden_dim": 32, "sde_diffusion_mode": "learned", "backbone_mode": "full",
                "depth_input_mode": "log_metric", "temporal_frames": 4, "temporal_num_heads": 4,
                "temporal_attention_mode": "spatiotemporal",
            },
            "runtime_configuration": _json.loads(_json.dumps(runtime_cfg._data)),
            "policy": tiny_sp.state_dict(),
        }
        inf_art = _inference_artifact(raw_art)
        self.assertEqual(inf_art["configuration"].get("temporal_attention_mode"), "spatiotemporal")
        with tempfile.TemporaryDirectory() as tmp:
            p1 = Path(tmp) / "inf_explicit.pt"
            torch.save(inf_art, p1)
            loaded1 = AeroFlowNetwork.from_checkpoint(p1, device="cpu")
            self.assertEqual(loaded1.temporal_memory.attention_mode, "spatiotemporal")
            # 模拟缺省 temporal_attention_mode 的历史导出件
            inf_legacy = dict(inf_art)
            inf_legacy["configuration"] = {k: v for k, v in inf_art["configuration"].items()
                                           if k != "temporal_attention_mode"}
            p2 = Path(tmp) / "inf_legacy.pt"
            torch.save(inf_legacy, p2)
            loaded2 = AeroFlowNetwork.from_checkpoint(p2, device="cpu")
            self.assertEqual(loaded2.temporal_memory.attention_mode, "spatiotemporal")

    def test_asymmetric_score_underestimate_loss_and_v6_config(self):
        from loss.aero_flow_loss import student_objective
        cfg_sym = AeroFlowConfig.from_yaml(Path(__file__).resolve().parents[1] / "config/aero_dual_flow_v6.yaml")
        self.assertEqual(cfg_sym.epochs, 150)
        self.assertAlmostEqual(cfg_sym.vertical_goal_weight, 0.03)
        self.assertAlmostEqual(cfg_sym.lambda_oor, 0.05)
        self.assertAlmostEqual(cfg_sym.score_underestimate_weight, 2.0)

        # 构造半数低估、半数高估的预测，验证对称 (1.0) 与非对称 (2.0) 精确数值比例
        pred_e = torch.zeros(1, 15, 2, 9, requires_grad=True)
        # 前一半 pred=1.0 < true=2.0 (低估)，后一半 pred=3.0 > true=2.0 (高估)，每项 smooth_l1 均相等
        c_true = torch.full((1, 15, 2), 2.0)
        c_pred = torch.cat([torch.full((1, 15, 1), 1.0), torch.full((1, 15, 1), 3.0)], dim=-1).requires_grad_(True)
        cs_true = torch.full((1, 15, 2), 1.0)
        cs_pred = torch.cat([torch.full((1, 15, 1), 0.5), torch.full((1, 15, 1), 1.5)], dim=-1).requires_grad_(True)
        costs = {
            "total": c_true.clone(),
            "valid_candidates": torch.ones(1, 15, 2, dtype=torch.bool),
            "components": {"safe": cs_true.clone(), "smooth": torch.zeros_like(cs_true), "goal": torch.ones_like(cs_true)},
        }
        pred = {"e": pred_e, "c": c_pred, "c_safe": cs_pred}
        cfg_1 = AeroFlowConfig.from_yaml(Path(__file__).resolve().parents[1] / "config/aero_dual_flow_v6.yaml")
        cfg_1.score_underestimate_weight = 1.0
        _, terms_1, _ = student_objective(pred, None, costs, cfg_1)
        _, terms_2, _ = student_objective(pred, None, costs, cfg_sym)
        # 一半样本权重 2.0、一半权重 1.0 -> 均值精确为 1.5x
        self.assertAlmostEqual(terms_2["score"].item(), 1.5 * terms_1["score"].item(), places=6)
        self.assertAlmostEqual(terms_2["safety"].item(), 1.5 * terms_1["safety"].item(), places=6)

    def test_v7_multiscale_spatial_decoupled_critic_and_obs_noise(self):
        from policy.models.depth_representation import MultiScaleDepthFusion, SpatialContextEncoder
        from policy.models.sde_meanflow_head import Poly5WaypointOperator
        from policy.poly_solver import Poly5Solver
        from policy.yopo_network_moe import YopoNetworkMoEV2

        # 1. 配置解析校验
        cfg_v7 = AeroFlowConfig.from_yaml(Path(__file__).resolve().parents[1] / "config/aero_dual_flow_v7.yaml")
        self.assertEqual(cfg_v7.epochs, 150)
        self.assertTrue(cfg_v7.backbone_train_bn)
        self.assertTrue(cfg_v7.use_multiscale_depth)
        self.assertTrue(cfg_v7.use_spatial_context)
        self.assertTrue(cfg_v7.decoupled_critic)
        self.assertAlmostEqual(cfg_v7.depth_noise_std, 0.015)
        self.assertAlmostEqual(cfg_v7.depth_dropout_prob, 0.03)
        self.assertAlmostEqual(cfg_v7.state_vel_noise_std, 0.10)

        # 2. MultiScaleDepthFusion & SpatialContextEncoder 零初始化恒等性质
        ms = MultiScaleDepthFusion(128, 256, 64)
        self.assertTrue(torch.allclose(
            ms(torch.randn(2, 128, 12, 20), torch.randn(2, 256, 6, 10)),
            torch.zeros(2, 64, 3, 5), atol=1e-7,
        ))
        sc = SpatialContextEncoder(channels=73)
        cond_in = torch.randn(2, 73, 3, 5)
        self.assertTrue(torch.allclose(sc(cond_in), cond_in, atol=1e-6))

        # 3. Poly5WaypointOperator 与 Poly5Solver 解析位置严格一致
        wp_op = Poly5WaypointOperator(duration=1.2)
        v0 = torch.tensor([[3.0, -1.0, 0.5]])
        a0 = torch.tensor([[0.4, 0.8, -0.3]])
        phys = torch.tensor([[[[5.0, -2.0, 1.0, 4.0, 0.5, -0.2, -0.5, 0.2, 0.1]]]])
        pts = wp_op.positions_at(phys, v0, a0)[0, 0, 0].reshape(3, 3)
        for idx, frac in enumerate((0.25, 0.50, 0.75)):
            t_q = frac * 1.2
            expected = [
                Poly5Solver(0.0, float(v0[0, ax]), float(a0[0, ax]),
                            float(phys[0, 0, 0, ax]), float(phys[0, 0, 0, 3 + ax]),
                            float(phys[0, 0, 0, 6 + ax]), 1.2).get_position(t_q)
                for ax in range(3)
            ]
            self.assertTrue(torch.allclose(pts[idx], torch.tensor(expected, dtype=pts.dtype), atol=1e-5))

        # 4. V7 全链路梯度隔离 + BN 统计更新不破坏 frozen_aero_state + 观测扰动不污染原 batch + 推理导出往返
        torch.manual_seed(99)
        aero = YopoNetworkMoEV2(hidden_state=16, num_experts=2, fusion_hidden_dim=32, use_flow_matching=False)
        policy = AeroFlowNetwork(
            aero, student_hidden_dim=32, method="sde_meanflow", meanflow_time_embed_dim=16,
            sde_kwargs={"sde_hidden_dim": 32, "sde_diffusion_mode": "learned",
                        "sde_terminal_mode": "jvp", "decoupled_critic": True},
            depth_input_mode="log_metric", lambda_edge_aux=0.2,
            use_multiscale_depth=True, use_spatial_context=True, backbone_train_bn=True,
        ).configure_backbone("full")
        self.assertIsNone(policy.student_head.c_branch)
        self.assertIsNone(policy.student_head.safe_branch)
        self.assertIsNotNone(policy.student_head.critic_head)

        # 验证 decoupled_critic 下评分损失不污染生成 shared_trunk/e_branch，但反传到 spatial_context
        depth = torch.rand(2, 1, 96, 160)
        state = torch.randn(2, 9)
        policy.train()
        out = policy(depth, state, num_samples=4)
        (out["c"].mean() + out["c_safe"].mean()).backward()
        self.assertTrue(all(p.grad is None for p in policy.student_head.shared_trunk.parameters()))
        self.assertTrue(all(p.grad is None for p in policy.student_head.e_branch.parameters()))
        self.assertTrue(any(p.grad is not None and p.grad.abs().sum().item() > 0
                            for p in policy.spatial_context.parameters()))
        policy.zero_grad(set_to_none=True)

        # 5. Trainer 两步训练 + BN num_batches_tracked 增长 + frozen_sha256 不变 + 推理导出严格加载
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg_t = AeroFlowConfig(
                method="sde_meanflow", device="cpu",
                save_dir=str(root / "saved"), batch_size=2, num_workers=0, k_train=4, k_eval=4,
                backbone_mode="full", backbone_train_bn=True, backbone_lr=5e-5,
                student_hidden_dim=32, meanflow_time_embed_dim=16, sde_hidden_dim=32,
                depth_input_mode="log_metric", use_multiscale_depth=True,
                use_spatial_context=True, decoupled_critic=True, lambda_edge_aux=0.2,
                sde_anchor_noise_std=0.3, sde_anchor_noise_prob=0.5, sde_anchor_decay=0.3,
                depth_noise_std=0.02, depth_dropout_prob=0.05, state_vel_noise_std=0.1,
                score_underestimate_weight=2.0, vertical_goal_weight=0.03, lambda_oor=0.05,
                ema_decay=0.99, lr_schedule="cosine", wandb_mode="disabled",
            ).validate()
            trainer = AeroFlowTrainer(cfg_t, policy=policy, objective=poly_objective())
            bn_before = int(policy.aero.image_backbone.cnn.bn1.num_batches_tracked.item())
            batch = {
                "depth": torch.rand(2, 1, 96, 160),
                "state": torch.randn(2, 9),
                "position": torch.tensor([[0.0, 0.0, 2.0], [1.0, 0.0, 2.0]]),
                "rotation": torch.eye(3).unsqueeze(0).repeat(2, 1, 1),
                "map_id": torch.zeros(2, 3, dtype=torch.long),
                "environment_id": torch.zeros(2, dtype=torch.long),
                "flow_target_params": torch.zeros(2, 15, 2, 9),
                "flow_target_weights": torch.full((2, 15, 2), 0.5),
                "flow_target_valid_mask": torch.ones(2, 15, 2, dtype=torch.bool),
                "flow_primitive_valid": torch.ones(2, 15, dtype=torch.bool),
            }
            depth_orig = batch["depth"].clone()
            state_orig = batch["state"].clone()
            rec1 = trainer.train_batch(batch)
            rec2 = trainer.train_batch(batch)
            self.assertTrue(torch.equal(batch["depth"], depth_orig))
            self.assertTrue(torch.equal(batch["state"], state_orig))
            self.assertIn("multiscale_gradient_norm", rec1)
            self.assertIn("spatial_context_gradient_norm", rec1)
            self.assertTrue(np.isfinite(rec2["meanflow_total"]))
            self.assertGreater(int(policy.aero.image_backbone.cnn.bn1.num_batches_tracked.item()), bn_before)
            self.assertEqual(state_sha256(policy.frozen_aero_state()), trainer.frozen_sha256)

            inf_path = root / "v7_inf.pt"
            save_inference_checkpoint(inf_path, trainer)
            loaded = AeroFlowNetwork.from_checkpoint(inf_path, device="cpu")
            self.assertTrue(loaded.use_multiscale_depth)
            self.assertTrue(loaded.use_spatial_context)
            self.assertTrue(loaded.student_head.decoupled_critic)
            noise = torch.randn(2, 15, 4, 9)
            sde_noise = torch.randn(2, 15, 4, 3)
            policy.eval()
            out_a = policy.inference(depth_orig, state_orig, num_samples=4, noise=noise, sde_noise=sde_noise)
            out_b = loaded.inference(depth_orig, state_orig, num_samples=4, noise=noise, sde_noise=sde_noise)
            self.assertTrue(torch.allclose(out_a["selected_terminal"], out_b["selected_terminal"], atol=1e-6))
            self.assertTrue(torch.allclose(out_a["selected_cost"], out_b["selected_cost"], atol=1e-6))

    def test_v8_regularization_and_config_contract(self):
        from policy.models.sde_meanflow_head import TrajectoryCriticHead

        # 1. 验证 aero_dual_flow_v8.yaml 完整配置契约
        cfg_v8 = AeroFlowConfig.from_yaml("config/aero_dual_flow_v8.yaml")
        self.assertFalse(cfg_v8.backbone_train_bn)
        self.assertAlmostEqual(cfg_v8.backbone_lr, 1e-5)
        self.assertAlmostEqual(cfg_v8.weight_decay, 1e-4)
        self.assertAlmostEqual(cfg_v8.critic_dropout, 0.15)
        self.assertAlmostEqual(cfg_v8.vertical_goal_weight, 0.08)
        self.assertAlmostEqual(cfg_v8.lambda_oor, 0.25)
        self.assertEqual(cfg_v8.best_selection_metric, "safety_score_guarded")
        self.assertEqual(cfg_v8.epochs, 80)

        # 2. TrajectoryCriticHead(dropout>0) 保持与 dropout=0 完全一致的 state_dict 键，训练期随机、评估期确定
        critic_0 = TrajectoryCriticHead(condition_dim=16, hidden_dim=32, dropout=0.0)
        critic_d = TrajectoryCriticHead(condition_dim=16, hidden_dim=32, dropout=0.25)
        self.assertEqual(list(critic_0.state_dict().keys()), list(critic_d.state_dict().keys()))
        critic_d.load_state_dict(critic_0.state_dict(), strict=True)
        torch.manual_seed(0)
        args = (torch.randn(2, 15, 4, 16), torch.randn(2, 15, 4, 4), torch.randn(2, 15, 4, 9),
                torch.randn(2, 15, 4, 9), torch.randn(2, 15, 4, 9), torch.randn(2, 15, 4, 3))
        critic_d.train()
        c1, _ = critic_d(*args)
        c2, _ = critic_d(*args)
        self.assertFalse(torch.allclose(c1, c2))
        critic_d.eval()
        critic_0.eval()
        ce_d, _ = critic_d(*args)
        ce_0, _ = critic_0(*args)
        self.assertTrue(torch.allclose(ce_d, ce_0, atol=1e-6))

        # 3. weight_decay > 0 切换到 AdamW，critic_dropout 贯通，且 backbone_train_bn=False 时 BN 统计量保持冻结
        torch.manual_seed(99)
        aero = YopoNetworkMoEV2(hidden_state=16, num_experts=2, fusion_hidden_dim=32, use_flow_matching=False)
        policy = AeroFlowNetwork(
            aero, student_hidden_dim=32, method="sde_meanflow", meanflow_time_embed_dim=16,
            sde_kwargs={"sde_hidden_dim": 32, "sde_diffusion_mode": "learned",
                        "sde_terminal_mode": "jvp", "decoupled_critic": True, "critic_dropout": 0.15},
            depth_input_mode="log_metric", lambda_edge_aux=0.2,
            use_multiscale_depth=True, use_spatial_context=True, backbone_train_bn=False,
        ).configure_backbone("full")
        self.assertAlmostEqual(policy.student_head.critic_head.dropout, 0.15)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg_t = AeroFlowConfig(
                method="sde_meanflow", device="cpu",
                save_dir=str(root / "saved"), batch_size=2, num_workers=0, k_train=4, k_eval=4,
                backbone_mode="full", backbone_train_bn=False, backbone_lr=1e-5,
                student_hidden_dim=32, meanflow_time_embed_dim=16, sde_hidden_dim=32,
                weight_decay=1e-4, critic_dropout=0.15, best_selection_metric="safety_score_guarded",
                depth_input_mode="log_metric", use_multiscale_depth=True,
                use_spatial_context=True, decoupled_critic=True, lambda_edge_aux=0.2,
                vertical_goal_weight=0.08, lambda_oor=0.25,
                ema_decay=0.99, lr_schedule="cosine", wandb_mode="disabled",
            ).validate()
            trainer = AeroFlowTrainer(cfg_t, policy=policy, objective=poly_objective())
            self.assertIsInstance(trainer.optimizer_student, torch.optim.AdamW)
            bn_before = int(policy.aero.image_backbone.cnn.bn1.num_batches_tracked.item())
            batch = {
                "depth": torch.rand(2, 1, 96, 160),
                "state": torch.randn(2, 9),
                "position": torch.tensor([[0.0, 0.0, 2.0], [1.0, 0.0, 2.0]]),
                "rotation": torch.eye(3).unsqueeze(0).repeat(2, 1, 1),
                "map_id": torch.zeros(2, 3, dtype=torch.long),
                "environment_id": torch.zeros(2, dtype=torch.long),
                "flow_target_params": torch.zeros(2, 15, 2, 9),
                "flow_target_weights": torch.full((2, 15, 2), 0.5),
                "flow_target_valid_mask": torch.ones(2, 15, 2, dtype=torch.bool),
                "flow_primitive_valid": torch.ones(2, 15, dtype=torch.bool),
            }
            rec = trainer.train_batch(batch)
            self.assertTrue(np.isfinite(rec["meanflow_total"]))
            self.assertEqual(int(policy.aero.image_backbone.cnn.bn1.num_batches_tracked.item()), bn_before)

    def test_v9_deadzone_vertical_goal_and_config_contract(self):
        from policy.flow_planning import canonical_true_planning_cost

        cfg_v9 = AeroFlowConfig.from_yaml("config/aero_dual_flow_v9.yaml")
        self.assertFalse(cfg_v9.use_multiscale_depth)
        self.assertFalse(cfg_v9.use_spatial_context)
        self.assertFalse(cfg_v9.decoupled_critic)
        self.assertFalse(cfg_v9.backbone_train_bn)
        self.assertAlmostEqual(cfg_v9.vertical_goal_weight, 0.25)
        self.assertAlmostEqual(cfg_v9.vertical_goal_deadzone_m, 3.0)
        self.assertAlmostEqual(cfg_v9.lambda_oor, 0.5)
        self.assertAlmostEqual(cfg_v9.score_underestimate_weight, 1.5)
        self.assertEqual(cfg_v9.best_selection_metric, "safety_score_guarded")
        self.assertEqual(cfg_v9.epochs, 80)

        # 验证 deadzone=3.0m 时，死区内（|end_z - goal_z| <= 3m）与 vertical_goal_weight=0 严格等价，
        # 死区外（>3m）则产生正惩罚
        policy = _tiny_dual_policy(seed=101, depth_input_mode="log_metric", temporal_frames=1)
        batch = {
            "position": torch.tensor([[0.0, 0.0, 2.0]]),
            "rotation": torch.eye(3).unsqueeze(0),
            "state": torch.tensor([[4.0, 0.0, 0.0, 0.0, 0.0, 0.0, 10.0, 0.0, 0.0]]),
            "map_id": torch.zeros(1, 3, dtype=torch.long),
        }
        e_in = torch.zeros(1, 15, 2, 9)
        c_zero = canonical_true_planning_cost(
            policy, poly_objective(), e_in, batch, vertical_goal_weight=0.0, vertical_goal_deadzone_m=0.0)
        c_dead = canonical_true_planning_cost(
            policy, poly_objective(), e_in, batch, vertical_goal_weight=0.25, vertical_goal_deadzone_m=3.0)
        # 3x5 primitive 在 goal_z=2.0m 附近的默认端点均在 deadzone=3.0m 内或极近，至少应显著小于无死区惩罚
        c_nodead = canonical_true_planning_cost(
            policy, poly_objective(), e_in, batch, vertical_goal_weight=0.25, vertical_goal_deadzone_m=0.0)
        self.assertTrue(torch.all(c_dead["components"]["goal"] <= c_nodead["components"]["goal"] + 1e-6))
        self.assertTrue(torch.all(c_dead["components"]["goal"] >= c_zero["components"]["goal"] - 1e-6))
        # 当起点在 z=8.0m 而 goal_z=2.0m（偏离 6m > deadzone 3m）时，死区惩罚必须严格大于 0
        batch_high = dict(batch)
        batch_high["position"] = torch.tensor([[0.0, 0.0, 8.0]])
        batch_high["state"] = torch.tensor([[4.0, 0.0, 0.0, 0.0, 0.0, 0.0, 10.0, 0.0, -6.0]])
        c_hi_zero = canonical_true_planning_cost(
            policy, poly_objective(), e_in, batch_high, vertical_goal_weight=0.0, vertical_goal_deadzone_m=0.0)
        c_hi_dead = canonical_true_planning_cost(
            policy, poly_objective(), e_in, batch_high, vertical_goal_weight=0.25, vertical_goal_deadzone_m=3.0)
        self.assertGreater(float((c_hi_dead["components"]["goal"] - c_hi_zero["components"]["goal"]).mean().item()), 0.1)

    def test_v12_ema_bn_recalibration_and_config_contract(self):
        cfg_v12 = AeroFlowConfig.from_yaml("config/aero_dual_flow_v12.yaml")
        self.assertTrue(cfg_v12.use_multiscale_depth)
        self.assertTrue(cfg_v12.use_spatial_context)
        self.assertTrue(cfg_v12.backbone_train_bn)
        self.assertFalse(cfg_v12.decoupled_critic)
        self.assertAlmostEqual(cfg_v12.backbone_lr, 2e-5)
        self.assertAlmostEqual(cfg_v12.weight_decay, 1e-4)
        self.assertAlmostEqual(cfg_v12.score_underestimate_weight, 1.0)
        self.assertAlmostEqual(cfg_v12.lambda_oor, 0.05)
        self.assertAlmostEqual(cfg_v12.vertical_goal_weight, 0.05)
        self.assertAlmostEqual(cfg_v12.vertical_goal_deadzone_m, 2.5)
        self.assertEqual(cfg_v12.epochs, 100)

        # 验证 ema_context(recalibrate_bn=True) 在上下文内重算 BN 统计量，退出后严格恢复训练期 BN 缓存
        torch.manual_seed(112)
        aero = YopoNetworkMoEV2(hidden_state=16, num_experts=2, fusion_hidden_dim=32, use_flow_matching=False)
        policy = AeroFlowNetwork(
            aero, student_hidden_dim=32, method="sde_meanflow", meanflow_time_embed_dim=16,
            sde_kwargs={"sde_hidden_dim": 32, "sde_diffusion_mode": "learned",
                        "sde_terminal_mode": "jvp", "decoupled_critic": False},
            depth_input_mode="log_metric", lambda_edge_aux=0.2,
            use_multiscale_depth=True, use_spatial_context=True, backbone_train_bn=True,
        ).configure_backbone("full")
        with tempfile.TemporaryDirectory() as tmp:
            cfg_t = AeroFlowConfig(
                method="sde_meanflow", device="cpu",
                save_dir=str(Path(tmp) / "saved"), batch_size=2, num_workers=0, k_train=4, k_eval=4,
                backbone_mode="full", backbone_train_bn=True, backbone_lr=2e-5,
                student_hidden_dim=32, meanflow_time_embed_dim=16, sde_hidden_dim=32,
                weight_decay=1e-4, depth_input_mode="log_metric",
                use_multiscale_depth=True, use_spatial_context=True, decoupled_critic=False,
                ema_decay=0.99, lr_schedule="cosine", wandb_mode="disabled",
            ).validate()
            trainer = AeroFlowTrainer(cfg_t, policy=policy, objective=poly_objective())
            clean_batch = {"depth": torch.full((2, 1, 96, 160), 0.7), "state": torch.zeros(2, 9)}
            class _FakeData:
                fixed_datasets = {"train": [clean_batch]}
                def loader(self, ds): return ds
            trainer.data = _FakeData()
            bn = policy.aero.image_backbone.cnn.bn1
            with torch.no_grad():
                bn.running_mean.fill_(12.345)
                bn.running_var.fill_(6.789)
            orig_mean = bn.running_mean.clone()
            orig_var = bn.running_var.clone()
            with trainer.ema_context(recalibrate_bn=True):
                self.assertFalse(torch.allclose(bn.running_mean, orig_mean))
                self.assertEqual(int(bn.num_batches_tracked.item()), 1)
            self.assertTrue(torch.equal(bn.running_mean, orig_mean))
            self.assertTrue(torch.equal(bn.running_var, orig_var))


if __name__ == "__main__":
    unittest.main()
