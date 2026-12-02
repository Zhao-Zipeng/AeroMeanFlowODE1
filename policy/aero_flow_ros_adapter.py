"""AERO-Flow ROS2 的纯推理/坐标适配，不依赖 ROS、cv_bridge、ESDF 或控制器。

阅读顺序：decode_depth_image -> preprocess_depth -> physical_observation ->
StudentPlanner.plan -> terminals_to_world -> make_polynomials。
所有状态向量都是物理单位；归一化只由冻结 AERO 的 extract_condition 内部执行一次。
"""

import cv2
import numpy as np
import torch

from config.config import cfg
from policy.aero_flow_network import AeroFlowNetwork
from policy.poly_solver import Poly5Solver, Polys5Solver


def decode_depth_image(message):
    """读取 ROS Image 的米制 32FC1（模拟器），兼容行 padding 与字节序。

    不依赖 cv_bridge 的 NumPy ABI。此入口不猜测 16UC1 的距离单位，遇到其他编码报错。
    message 只需有 encoding/height/width/step/is_bigendian/data 字段，便于离线测试。
    """
    if message.encoding != "32FC1":
        raise ValueError(f"模拟器深度图要求 32FC1，实际为 {message.encoding}")
    height, width, step = int(message.height), int(message.width), int(message.step)
    if min(height, width) <= 0 or step < width * 4 or len(message.data) < height * step:
        raise ValueError("深度图尺寸、行步长或缓冲区长度无效")
    # 每像素四字节 float32；大小端来自 ROS 消息，不能直接假设所有数据都是本机字节序。
    dtype = np.dtype(">f4" if message.is_bigendian else "<f4")
    # step 是每行实际字节数，可能包含 padding；strides 避免把行尾填充误读成像素。
    return np.ndarray((height, width), dtype=dtype, buffer=message.data,
                      strides=(step, 4)).astype(np.float32, copy=True)


def preprocess_depth(depth_m, height, width):
    """保留旧模拟器预处理：最近邻缩放、20 m 截断、8-bit inpaint、归一化。

    输出 [1,1,H,W] float32。无效点先置零再转 uint8，避免 NaN 转整数警告；
    整帧没有有效距离时拒绝规划，不能凭全零图继续飞行。
    """
    image = np.asarray(depth_m, dtype=np.float32)
    if image.ndim != 2 or not image.size:
        raise ValueError("深度图必须为非空二维数组")
    if image.shape != (height, width):
        image = cv2.resize(image, (width, height), interpolation=cv2.INTER_NEAREST)
    # +Inf 沿用原逻辑视为超出量程；NaN、-Inf、过近/负距离作为待插值点。
    # 20 米及更远映射到 1；网络看到的是归一化深度，不是原始米制数值。
    normalized = np.minimum(image, 20.) / 20.
    invalid = ~np.isfinite(normalized) | (normalized < .04 / 20.)
    if invalid.all():
        raise ValueError("整帧深度无有效采样，暂停规划")
    normalized = np.where(invalid, 0., normalized)
    image_u8 = (normalized * 255).astype(np.uint8)
    # 沿用原预处理的 8 位插值路径；这一步会引入量化，不是对 float32 原图直接插值。
    filled = cv2.inpaint(image_u8, invalid.astype(np.uint8), 1, cv2.INPAINT_NS)
    return (filled.astype(np.float32) / 255.)[None, None]


def physical_observation(position, velocity, acceleration, goal, rotation_wc):
    """world -> 与深度图对齐的规划坐标系，返回未归一化 [1,9] 的 v/a/相对目标。

    rotation_wc 沿用原脚本 R_wb @ R_bc；默认相机安装角为 0。
    里程计线速度按原模拟器约定为世界系，不用于未适配的真实无人机话题。
    """
    # 行顺序严格是 [速度,加速度,目标-当前位置]；与网络 state 的九维排列一致。
    vectors = np.stack((velocity, acceleration, np.asarray(goal) - position))
    # 行向量右乘 R_wc 等价于列向量左乘 R_wc.T，表示 world -> 规划坐标系。
    result = (vectors @ rotation_wc).reshape(1, 9).astype(np.float32)
    if not np.isfinite(result).all():
        raise ValueError("里程计/目标产生了非有限状态")
    return result


def terminals_to_world(terminals, rotation_wc, start_position):
    """[N,9] 物理终端 -> [N,3,3] 世界系行布局 [pT;vT;aT]。

    旋转作用于 p/v/a；平移只加在 pT 上，且只加一次。这里不再执行 lattice 解码。
    """
    terminals = np.asarray(terminals)
    if terminals.ndim != 2 or terminals.shape[-1] != 9:
        raise ValueError("物理终端必须为 [N,9]")
    # 与 physical_observation 方向相反：行向量右乘 R_wc.T，将局部终端转回 world。
    result = terminals.reshape(-1, 3, 3) @ np.asarray(rotation_wc).T
    result[:, 0] += np.asarray(start_position)
    if not np.isfinite(result).all():
        raise ValueError("非有限的世界系终端")
    return result


def make_polynomials(start, terminal, duration):
    """复用原三轴 Poly5Solver；start/terminal 都是世界系 [p;v;a]，形状 [3,3]。"""
    if duration <= 0 or not np.isfinite(duration):
        raise ValueError("轨迹时长必须有限且为正")
    # 分别求 x/y/z 的五次多项式；每轴由起终点的位置、速度、加速度六个边界值确定。
    return tuple(Poly5Solver(*start[:, axis], *terminal[:, axis], duration) for axis in range(3))


def sample_trajectories(start, terminals, duration, points=21):
    """可视化候选轨迹，返回 candidate-major 的 [N*points,3]，便于 repeat(c, points)。"""
    times = np.linspace(0., duration, points)
    return np.stack([Polys5Solver(*start[:, axis], terminals[:, 0, axis],
                                 terminals[:, 1, axis], terminals[:, 2, axis], duration)
                     .get_position(times) for axis in range(3)], axis=-1).astype(np.float32)


class StudentPlanner:
    """ROS 无关的单步 Student 运行器，网络推理不执行 Teacher/旧 CostHead/ESDF。

    不设置 cfg['train']=False：保留 checkpoint 的训练尺度，网络 eval 与 cfg.train 无关。
    当前不支持改变执行速度缩放；如需换尺度，必须另行验证时空变换与闭环性能。
    """

    def __init__(self, policy, num_samples=8, seed=0, noise_mode="fresh"):
        if isinstance(num_samples, bool) or not isinstance(num_samples, int) or num_samples < 1:
            raise ValueError("num_samples 必须为正整数")
        if noise_mode not in ("fresh", "fixed"):
            raise ValueError("noise_mode must be fresh or fixed")
        self.policy = policy.requires_grad_(False).eval()
        self.device = next(policy.parameters()).device
        self.num_samples, self.noise_mode = num_samples, noise_mode
        # 节点使用自己的 RNG；相同种子重启得到相同噪声序列，但不保证闭环轨迹逐位一致。
        self.generator = torch.Generator(device=self.device).manual_seed(seed)
        self.fixed_noise = None
        self.height, self.width = int(cfg["image_height"]), int(cfg["image_width"])
        self.duration = policy.state_transform.lattice_primitive.segment_time

    @classmethod
    def load(cls, checkpoint, device="cuda:0", **kwargs):
        device = torch.device(device)
        if device.type == "cuda":
            if not torch.cuda.is_available():
                raise RuntimeError("CUDA 不可用；离线检查可显式 --device cpu，不自动回退飞行推理")
            torch.cuda.set_device(device)
        # cfg.train 控制项目中的物理尺度分支；它不是 torch.nn.Module.training。
        if cfg["train"] is not True:
            raise ValueError("请独立启动新节点，保持 cfg.train=True 的训练尺度；不要先运行旧节点初始化")
        policy = AeroFlowNetwork.from_checkpoint(checkpoint, device)
        return cls(policy, **kwargs)

    @torch.inference_mode()
    def plan(self, depth, physical_state, return_all=True):
        """depth [1,1,H,W]、physical_state [1,9]；返回 CPU 数组，复制同时完成 CUDA 同步。"""
        depth = torch.as_tensor(depth, device=self.device, dtype=torch.float32)
        state = torch.as_tensor(physical_state, device=self.device, dtype=torch.float32)
        if depth.shape != (1, 1, self.height, self.width) or state.shape != (1, 9):
            raise ValueError("ROS 单帧输入应为 depth [1,1,H,W]、物理 state [1,9]")
        if not torch.isfinite(depth).all() or not torch.isfinite(state).all():
            raise ValueError("非有限的网络输入")
        # fixed 复用噪声但仍使用每帧新观测；它不会把模型输出或飞行轨迹固定住。
        if self.noise_mode == "fixed" and self.fixed_noise is not None:
            noise = self.fixed_noise
        else:
            noise = torch.randn(1, 15, self.num_samples, 9, device=self.device, generator=self.generator)
            if self.noise_mode == "fixed":
                self.fixed_noise = noise
        # 一次调用输出候选、成本与选中终端；Teacher 分支虽在权重中，但此路径不执行。
        result = self.policy.inference(depth, state, noise=noise)
        index = int(result["selected_index"].item())
        # 可视化时只对 raw e 解码所有候选；selected_terminal 本身绝不再次解码。
        candidates = (self.policy.state_transform.pred_to_endstate_flow(result["e"])
                      .flatten(1, 2)[0] if return_all else result["selected_terminal"])
        scores = result["c"].flatten() if return_all else result["selected_cost"]
        # raw OOR 看的是限幅前选中候选的九维参数，表示参数越界，不等于物理碰撞。
        selected_raw = result["e"].flatten(1, 2)[0, index]
        return {"selected_terminal": result["selected_terminal"][0].cpu().numpy(),
                "terminals": candidates.cpu().numpy(), "scores": scores.cpu().numpy(),
                "selected_index": index, "primitive_index": index // self.num_samples,
                "sample_index": index % self.num_samples,
                "selected_cost": float(result["selected_cost"].item()),
                "selected_raw_oor": bool((selected_raw.abs() > 1).any().item())}

    def warm_up(self):
        """预热不消费正式飞行噪声序列；零物理状态、全量程深度仅用于离线推理。"""
        # 预热可能初始化 GPU 算子；先保存再恢复 RNG，避免预热次数改变正式测试噪声。
        rng, fixed = self.generator.get_state(), self.fixed_noise
        try:
            return self.plan(np.ones((1, 1, self.height, self.width), np.float32),
                             np.zeros((1, 9), np.float32))
        finally:
            self.generator.set_state(rng)
            self.fixed_noise = fixed
