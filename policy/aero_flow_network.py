"""AERO 表征 + 可切换生成策略：distill 双 head 或 meanflow 单 head。

method=meanflow 时不创建 flow_head；student_head 名称仅为兼容现有 e/c 推理接口，
实际模块为 AeroMeanFlowHead，直接通过 MeanFlow identity 和轨迹/评分损失训练。

约定 B=观测数，P=15=3*5，K=每个 primitive 的噪声样本数，D=9。
MeanFlow 只有一个新 head；旧 distill 分支的两个 head 参数独立。
在线调用 inference；MeanFlow 训练直接复用 condition 调用 head.terminal 和 head.forward。
"""

import torch
from torch import nn
from torch.nn import functional as F

from config.config import cfg
from policy.flow_checkpoint import load_aero_checkpoint
from policy.models.aero_flow_head import AeroFlowStudentHead
from policy.models.flow_head import PrimitiveFlowGenerator
from policy.models.meanflow_head import AeroMeanFlowHead


class AeroFlowNetwork(nn.Module):
    """完整策略容器；distill 部署不执行 Teacher，meanflow 则根本不包含 Teacher。"""
    def __init__(self, aero, student_hidden_dim=256, method="distill", meanflow_time_embed_dim=64):
        super().__init__()
        if getattr(aero, "use_flow_matching", False):
            raise ValueError("aero must be the deterministic baseline, without old Flow/Cost heads")
        # 默认冻结以兼容历史权重；trainer 按实验配置选择可训练的表征层。
        self.aero = aero.requires_grad_(False).eval()
        self.backbone_mode = "frozen"
        # condition = state(9) + 原 image backbone 输出；不重新设计 representation。
        condition_dim = aero.image_backbone.cnn.output_layer.out_channels + 9
        if method not in ("distill", "meanflow"):
            raise ValueError("Unknown generation method")
        self.method = method
        # 提前 return 意味着后面的 FM Teacher 根本不会构建，而非构建后冻结。
        if method == "meanflow":
            self.student_head = AeroMeanFlowHead(condition_dim, student_hidden_dim, meanflow_time_embed_dim)
            return
        self.flow_head = PrimitiveFlowGenerator(
            condition_dim, int(cfg["flow"]["hidden_dim"]),
            int(cfg["flow"]["time_embed_dim"]), int(cfg["flow"]["primitive_embed_dim"]))
        # Teacher 与 Student 仅使用相同的 primitive 几何数值，两个 head 的可训练权重相互独立。
        self.student_head = AeroFlowStudentHead(
            condition_dim, self.flow_head.primitive_geometry, student_hidden_dim)

    @classmethod
    def from_aero_checkpoint(cls, path, device="cpu", student_hidden_dim=256,
                             method="distill", meanflow_time_embed_dim=64):
        """新训练：严格加载原 AERO，再按 method 构建新 head；MeanFlow e 末层零初始化。"""
        aero = load_aero_checkpoint(path, torch.device(device), use_flow_matching=False)
        return cls(aero, student_hidden_dim, method, meanflow_time_embed_dim).to(device)

    @classmethod
    def from_checkpoint(cls, path, device="cpu"):
        """加载精简推理权重或旧完整快照，无需原 AERO/Phase checkpoint 或数据集。"""
        import json
        from policy.aero_flow_checkpoint import ALL_FORMATS, artifact_method, safe_load
        from policy.yopo_network_moe import YopoNetworkMoEV2
        artifact = safe_load(path)
        if artifact.get("format") not in ALL_FORMATS:
            raise ValueError("Expected an AERO-Flow e/c Student checkpoint")
        # 权重一致还不够：角度、距离、轨迹时长等解码尺度也必须与训练时一致。
        if artifact["runtime_configuration"] != json.loads(json.dumps(cfg._data)):
            raise ValueError("Inference requires the checkpoint's original traj_opt configuration")
        state = artifact["policy"]
        # 从保存的张量形状恢复原 MoE 架构，不依赖可能已改变的原入口默认参数。
        experts, fusion_hidden = state["aero.fusion_moe.router.router.1.weight"].shape[:2]
        hidden = state["aero.image_backbone.cnn.output_layer.weight"].shape[0]
        aero = YopoNetworkMoEV2(hidden_state=hidden, num_experts=experts,
                               fusion_hidden_dim=fusion_hidden, use_flow_matching=False)
        # 从文件格式还原方法，再还原 head 宽度/时间维度，避免把旧 Student 当作 MeanFlow 加载。
        policy = cls(aero, artifact["configuration"]["student_hidden_dim"],
                     artifact_method(artifact), artifact["configuration"].get("meanflow_time_embed_dim", 64))
        policy.configure_backbone(artifact["configuration"].get("backbone_mode", "frozen"))
        # strict=True 要求所有键和形状匹配，不允许漏加载某个分支后悄悄使用随机参数。
        policy.load_state_dict(state, strict=True)
        return policy.to(device).requires_grad_(False).eval()

    @property
    def state_transform(self):
        """统一使用原 AERO 的 lattice 解码，避免 Teacher/Student 各维护一套坐标。"""
        return self.aero.state_transform

    def configure_backbone(self, mode="frozen"):
        """选择生成损失可更新的表征层；旧 yopo_head 始终作为冻结参考输出头。"""
        if mode not in ("frozen", "partial", "full"):
            raise ValueError("backbone_mode must be frozen, partial or full")
        self.aero.requires_grad_(False)
        if mode == "partial":
            self.aero.image_backbone.cnn.layer4.requires_grad_(True)
            self.aero.image_backbone.cnn.output_layer.requires_grad_(True)
            self.aero.fusion_moe.requires_grad_(True)
        elif mode == "full":
            self.aero.image_backbone.requires_grad_(True)
            self.aero.fusion_moe.requires_grad_(True)
        self.backbone_mode = mode
        # eval 固定 BN 运行统计/Dropout；它不会关闭已解冻参数的 autograd 梯度。
        self.aero.eval()
        return self

    def frozen_aero_state(self, state=None):
        """未训练的参数及全部 buffers；BN 运行统计在三种模式下都保持固定。"""
        trainable = {name for name, parameter in self.aero.named_parameters() if parameter.requires_grad}
        state = self.aero.state_dict() if state is None else state
        return {name: value for name, value in state.items() if name not in trainable}

    def train(self, mode=True):
        """固定 BN/Dropout 的运行行为，但不阻断所选卷积、MoE、BN affine 参数的梯度。"""
        super().train(mode)
        # eval 固定 BN 运行统计/Dropout；它不会关闭已解冻参数的 autograd 梯度。
        self.aero.eval()
        return self

    def extract_condition(self, depth, state):
        """depth [B,1,96,160]；state [B,9] 是机体系物理 v/a/相对目标。

        原 extract_condition 内负责 clone、归一化和 primitive 坐标变换；不要在此重复归一化。
        返回 [B,C,3,5]；解冻时保留 MeanFlow 三项 loss 到表征的梯度。
        只有旧 FM Teacher 的训练调用在外部 detach h。
        """
        return self.aero.extract_condition(depth, state)

    @torch.no_grad()
    def teacher_terminal(self, condition, noise, num_steps=4):
        """Teacher 采样只提供蒸馏目标，不建立多步 Euler 的反向图。"""
        # noise 的第 2 维就是 K；同一份 noise 还会交给 Student，保证一一配对蒸馏。
        # no_grad/detach 使 Teacher 输出成为固定标签，Student backward 不穿过 Euler 积分。
        if self.method != "distill":
            raise RuntimeError("MeanFlow has no Teacher")
        return self.flow_head.sample(condition, noise.shape[2], num_steps, noise).detach()

    @torch.no_grad()
    def baseline_from_condition(self, condition):
        """原确定性 AERO：每个 primitive 只有一个终端，用自己的 c 选基线轨迹。"""
        output = self.aero.yopo_head(condition)
        # 原 head 的前 9 个通道是终端参数，第 10 个通道是成本。
        # reshape 后补出 K=1 维，便于与 Student 共用候选代价评估函数。
        e = output[:, :9].tanh().flatten(2).transpose(1, 2).unsqueeze(2)
        c = F.softplus(output[:, 9]).flatten(1)
        return e, c

    def forward(self, depth, state, num_samples=8, noise=None):
        """返回全部生成候选，不做轨迹解码；显式 noise 时以它的 K 为准。

        返回 e [B,15,K,9]、c/c_safe [B,15,K]。不传 noise 则每次重新抽样；
        对比两次输出时应传相同 noise，不能把随机采样差异误判成网络不确定性。
        """
        # 这里的特征网格有 15 个位置，每个位置有 C 个通道；不是输入只有 15 维。
        condition = self.extract_condition(depth, state)
        if noise is None:
            if not isinstance(num_samples, int) or isinstance(num_samples, bool) or num_samples < 1:
                raise ValueError("num_samples must be a positive integer")
            noise = torch.randn(len(depth), 15, num_samples, 9, device=condition.device,
                                dtype=condition.dtype)
        # MeanFlow head 的默认 t=1，和训练时优化轨迹/评分的端点保持一致。
        return self.student_head(condition, noise)

    @torch.no_grad()
    def inference(self, depth, state, num_samples=8, noise=None):
        """在线路径不调用 Teacher、ESDF 或 YOPOLoss；c 直接决定 global winner。"""
        prediction = self(depth, state, num_samples, noise)
        e, c = prediction["e"], prediction["c"]
        # flatten 顺序为 primitive-major：flat_index = primitive_index * K + sample_index。
        # c 已包含安全成本；此处不再加 c_safe，也没有硬碰撞阈值过滤。
        # [B,15,K] -> [B,15*K]；每个观测只选一个最小成本候选，不是每个 primitive 各选一条。
        # 例如 K=4、index=9，则 primitive=2、sample=1，均为从 0 开始的索引。
        index = c.flatten(1).argmin(-1)
        # raw e 是归一化参数，不能直接当成米制坐标；必须限幅后交给 lattice 解码。
        physical = self.state_transform.pred_to_endstate_flow(e.clamp(-1, 1))
        # physical/selected_terminal 为机体系 [pT,vT,aT]，不是世界系轨迹采样点。
        # 高级索引按 batch 配对取值：第 b 个观测拿自己的 index[b]，不会串到别的观测。
        batch_index = torch.arange(len(e), device=e.device)
        return {**prediction, "selected_index": index,
                "primitive_index": index // e.shape[2], "sample_index": index % e.shape[2],
                "selected_e": e.flatten(1, 2)[batch_index, index].clamp(-1, 1),
                "selected_terminal": physical.flatten(1, 2)[batch_index, index],
                "selected_cost": c.flatten(1)[batch_index, index]}
