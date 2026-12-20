"""Action-Local SDE 引导的条件 MeanFlow / 0-JVP 轨迹生成头。

模块职责：
1. Poly5LookaheadOperator：将 Poly5 在前视物理时刻 delta 处的加速度表达为起止边界的精确线性算子，
   支持全批量 PyTorch 自动求导与离线 Target V2 配对动作提取。
2. ActionLocalSDETubeHead：以当前规划系参考加速度 a0 为锚点，为每个 primitive 预测漂移 mu 与
   有界扩散尺度 sigma_eff = sigma_init * G_psi，通过一步 Euler-Maruyama 采样早段动作提议 u。
   drift_net 与 scale_net 参数完全独立，保证 Prop. 4.3 的梯度解耦（d L_drift / d G_psi = 0）。
3. AeroSDEMeanFlowHead：将早段动作提议 u 归一化后作为条件输入共享 MLP，输出 9D 终端 e 与
   成本预测 c / c_safe；支持 jvp（条件 MeanFlow）与 zero_jvp（Action-Local 0-JVP 端点回归）两种模式。
"""

import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from config.config import cfg
from policy.models.flow_head import SinusoidalTimeEmbedding
from policy.poly_solver import Poly5Solver
from policy.primitive import LatticePrimitive
from policy.state_transform import StateTransform


class Poly5LookaheadOperator(nn.Module):
    """Poly5 在给定物理前视时刻 delta 处的精确线性加速度算子。

    在局部规划系下 p0 = 0，因此：
        a_Poly5(delta) = c_v0 * v0 + c_a0 * a0 + c_pT * pT + c_vT * vT + c_aT * aT
    其中 6 维系数 [c_p0, c_v0, c_a0, c_pT, c_vT, c_aT] 由 Poly5Solver 单位边界一次求得并注册为 buffer。
    """

    def __init__(self, duration=None, lookahead_dt=0.10):
        super().__init__()
        if duration is None:
            duration = float(LatticePrimitive.get_instance().segment_time)
        duration = float(duration)
        lookahead_dt = float(lookahead_dt)
        if duration <= 0 or not math.isfinite(duration):
            raise ValueError(f"duration must be positive and finite, got {duration}")
        if lookahead_dt <= 0 or lookahead_dt >= duration or not math.isfinite(lookahead_dt):
            raise ValueError(f"lookahead_dt must lie in (0, {duration}), got {lookahead_dt}")
        self.duration = duration
        self.lookahead_dt = lookahead_dt
        coeff = Poly5Solver(*np.eye(6), duration).get_acceleration(lookahead_dt)
        self.register_buffer("accel_coeff", torch.as_tensor(coeff, dtype=torch.float32))

    def acceleration_at(self, physical_ends, state):
        """physical_ends: [B,15,K,9] (pT,vT,aT in planning frame); state: [B,9] (v0,a0,goal_rel)."""
        c = self.accel_coeff.to(device=physical_ends.device, dtype=physical_ends.dtype)
        pT, vT, aT = physical_ends.split(3, dim=-1)
        v0 = state[:, :3]
        a0 = state[:, 3:6]
        initial = c[1] * v0 + c[2] * a0
        return initial[:, None, None] + c[3] * pT + c[4] * vT + c[5] * aT

    def increment_at(self, physical_ends, state):
        """返回相对起始参考加速度的增量 a_Poly5(delta) - a0，形状 [B,15,K,3]。"""
        return self.acceleration_at(physical_ends, state) - state[:, None, None, 3:6]


class Poly5WaypointOperator(nn.Module):
    """Poly5 在多个中途时刻（默认 0.25T, 0.50T, 0.75T）的精确线性 3D 位置算子。

    在局部规划系下 p0 = 0，因此每个时刻 tau 的三维位置满足：
        p_Poly5(tau) = c_v0(tau)*v0 + c_a0(tau)*a0 + c_pT(tau)*pT + c_vT(tau)*vT + c_aT(tau)*aT
    用于把每条候选轨迹的完整 3D 中途骨架零开销喂给独立评分头。
    """

    def __init__(self, duration=None, fractions=(0.25, 0.50, 0.75)):
        super().__init__()
        if duration is None:
            duration = float(LatticePrimitive.get_instance().segment_time)
        duration = float(duration)
        if duration <= 0 or not math.isfinite(duration):
            raise ValueError(f"duration must be positive and finite, got {duration}")
        self.duration = duration
        self.fractions = tuple(float(f) for f in fractions)
        solver = Poly5Solver(*np.eye(6), duration)
        coeffs = np.stack([solver.get_position(f * duration) for f in self.fractions], axis=0)  # [M, 6]
        self.register_buffer("pos_coeff", torch.as_tensor(coeffs, dtype=torch.float32))

    def positions_at(self, physical_ends, v0, a0):
        """physical_ends: [B,15,K,9]; v0/a0: [B,3] -> [B,15,K,3*M]。"""
        c = self.pos_coeff.to(device=physical_ends.device, dtype=physical_ends.dtype)  # [M, 6]
        pT, vT, aT = physical_ends.split(3, dim=-1)  # each [B,15,K,3]
        # initial: [B, 1, 1, M, 3]
        init = (
            c[None, None, None, :, 1:2] * v0[:, None, None, None, :]
            + c[None, None, None, :, 2:3] * a0[:, None, None, None, :]
        )
        term = (
            c[None, None, None, :, 3:4] * pT.unsqueeze(-2)
            + c[None, None, None, :, 4:5] * vT.unsqueeze(-2)
            + c[None, None, None, :, 5:6] * aT.unsqueeze(-2)
        )
        pts = init + term  # [B, 15, K, M, 3]
        return pts.reshape(*physical_ends.shape[:-1], -1)


def soft_bound_unit(x, margin=0.80):
    """C^2 smooth bound: exact identity on [-margin, margin], smooth tanh saturation into (-1, 1)."""
    m = float(margin)
    scale = 1.0 - m
    abs_x = x.abs()
    excess = F.relu(abs_x - m)
    sat = m + scale * torch.tanh(excess / scale)
    return torch.where(abs_x <= m, x, x.sign() * sat)


class TrajectoryCriticHead(nn.Module):
    """独立轨迹感知评分头：直接结合带空间上下文的视觉条件与候选 3D 轨迹几何打分。

    与轨迹生成头 shared_trunk 完全解耦，接收 detached 候选端点/物理终点/3 个中途路径点，
    消除生成-评分梯度打架；同时梯度经 tokens 回传视觉表征，把真实 ESDF 几何安全刻进主干。
    """

    def __init__(self, condition_dim, hidden_dim=256, num_waypoints=3, dropout=0.0):
        super().__init__()
        in_dim = int(condition_dim) + 4 + 9 + 9 + 3 * int(num_waypoints) + 3
        self.dropout = float(dropout)
        self.in_norm = nn.LayerNorm(in_dim)
        self.trunk = nn.Sequential(
            nn.Linear(in_dim, int(hidden_dim)), nn.SiLU(),
            nn.Linear(int(hidden_dim), int(hidden_dim)), nn.SiLU(),
            nn.Linear(int(hidden_dim), int(hidden_dim)), nn.SiLU(),
        )
        self.c_out = nn.Linear(int(hidden_dim), 1)
        self.safe_out = nn.Linear(int(hidden_dim), 1)

    def forward(self, tokens_exp, geom_exp, e_det, phys_norm, waypoints_norm, u_norm):
        feat = torch.cat((tokens_exp, geom_exp, e_det, phys_norm, waypoints_norm, u_norm), dim=-1)
        h = self.in_norm(feat)
        for layer in self.trunk:
            h = layer(h)
            if self.dropout > 0.0 and isinstance(layer, nn.SiLU):
                h = F.dropout(h, p=self.dropout, training=self.training)
        c = F.softplus(self.c_out(h).squeeze(-1))
        c_safe = F.softplus(self.safe_out(h).squeeze(-1))
        return c, c_safe


class ActionLocalSDETubeHead(nn.Module):
    """以执行参考加速度 a0 为锚点的局部 SDE 动作管头（对应 SDE_Policy Section 4.1 & 4.3）。

    drift_net 与 scale_net 使用独立参数：
    - mu = clamp(a0 + rho * acc_scale * m_theta(h, geom, a0_norm), -u_bound, u_bound)
    - sigma_eff = sigma_init * G_psi(h.detach(), geom, a0_norm)   (单位: m/s^2, 即 sigma_psi * sqrt(dt))
    - u = clamp(mu + sigma_eff * xi, -u_bound, u_bound),  xi ~ N(0, I_3)
    """

    def __init__(self, condition_dim, hidden_dim=128, acc_scale=6.0, lookahead_dt=0.10,
                 rho=1.0, sigma_init=1.0, gain_min=0.1, gain_max=3.0,
                 diffusion_mode="learned", u_bound_scale=2.5):
        super().__init__()
        if diffusion_mode not in ("zero", "fixed", "learned"):
            raise ValueError("diffusion_mode must be zero, fixed or learned")
        if gain_min <= 0 or gain_max <= gain_min:
            raise ValueError("gain_min/gain_max must satisfy 0 < gain_min < gain_max")
        if not (gain_min < 1.0 < gain_max):
            raise ValueError("gain range must contain 1.0 for identity initialization")
        self.condition_dim = int(condition_dim)
        self.hidden_dim = int(hidden_dim)
        self.acc_scale = float(acc_scale)
        self.lookahead_dt = float(lookahead_dt)
        self.rho = float(rho)
        self.sigma_init = float(sigma_init)
        self.gain_min = float(gain_min)
        self.gain_max = float(gain_max)
        self.diffusion_mode = diffusion_mode
        self.u_bound = float(u_bound_scale) * self.acc_scale

        in_dim = self.condition_dim + 4 + 3
        self.drift_net = nn.Sequential(
            nn.Linear(in_dim, self.hidden_dim), nn.SiLU(),
            nn.Linear(self.hidden_dim, self.hidden_dim), nn.SiLU(),
        )
        self.drift_out = nn.Linear(self.hidden_dim, 3)
        # 零初始化漂移末层，确保训练起点精确锚定在 mu = clamp(a0)。
        nn.init.zeros_(self.drift_out.weight)
        nn.init.zeros_(self.drift_out.bias)

        self.scale_net = nn.Sequential(
            nn.Linear(in_dim, self.hidden_dim), nn.SiLU(),
            nn.Linear(self.hidden_dim, self.hidden_dim // 2), nn.SiLU(),
        )
        self.scale_out = nn.Linear(self.hidden_dim // 2, 3)
        # 零初始化权重并将偏置设为 logit((1 - gain_min)/(gain_max - gain_min))，使初始 G_psi == 1。
        init_frac = (1.0 - self.gain_min) / (self.gain_max - self.gain_min)
        init_bias = math.log(init_frac / (1.0 - init_frac))
        nn.init.zeros_(self.scale_out.weight)
        nn.init.constant_(self.scale_out.bias, init_bias)

    def parameters_drift(self):
        return list(self.drift_net.parameters()) + list(self.drift_out.parameters())

    def parameters_scale(self):
        return list(self.scale_net.parameters()) + list(self.scale_out.parameters())

    def forward(self, tokens, geometry, a0, num_samples=8, sde_noise=None,
                deterministic=False, generator=None):
        """tokens: [B,15,C]; geometry: [B,15,4]; a0: [B,3] (physical m/s^2)."""
        batch_size = tokens.shape[0]
        anchor = a0[:, None, :].expand(batch_size, 15, 3)
        a0_norm = anchor / self.acc_scale
        drift_in = torch.cat((tokens, geometry, a0_norm), dim=-1)
        drift_raw = self.drift_out(self.drift_net(drift_in))
        mu_unclipped = anchor + self.rho * self.acc_scale * drift_raw
        mu = mu_unclipped.clamp(-self.u_bound, self.u_bound)

        if self.diffusion_mode == "zero":
            sigma = torch.zeros_like(mu)
        elif self.diffusion_mode == "fixed":
            sigma = torch.full_like(mu, self.sigma_init)
        else:
            # detach tokens 防止熵障对数项扰动视觉主干特征，同时保证 scale_net 仅由 L_diff 监督。
            scale_in = torch.cat((tokens.detach(), geometry, a0_norm), dim=-1)
            gain = self.gain_min + (self.gain_max - self.gain_min) * torch.sigmoid(
                self.scale_out(self.scale_net(scale_in)))
            sigma = self.sigma_init * gain

        if deterministic or self.diffusion_mode == "zero":
            xi = torch.zeros((batch_size, 15, num_samples, 3), device=tokens.device, dtype=tokens.dtype)
        elif sde_noise is not None:
            xi = sde_noise
        else:
            xi = torch.randn((batch_size, 15, num_samples, 3), device=tokens.device,
                             dtype=tokens.dtype, generator=generator)

        # u 采样在 sigma 与 mu 周围；u_detached 供终点头读取以隔离梯度。
        u_unclipped = mu.unsqueeze(2) + sigma.unsqueeze(2) * xi
        u = u_unclipped.clamp(-self.u_bound, self.u_bound)
        eps = 1e-4
        interior = (mu.abs().unsqueeze(2) < self.u_bound - eps) & (u.abs() < self.u_bound - eps)
        return {
            "mu": mu,
            "mu_unclipped": mu_unclipped,
            "sigma": sigma,
            "u": u,
            "xi": xi,
            "interior": interior,
        }


class AeroSDEMeanFlowHead(nn.Module):
    """Action-Local SDE 引导的条件轨迹与评分头。

    支持两种终端生成模式：
    - sde_terminal_mode="jvp"：条件 MeanFlow，输入 (h, z, geom, u_norm, t_emb)，用 JVP 学习条件分布。
    - sde_terminal_mode="zero_jvp"：Action-Local 0-JVP 端点回归，将 z 置零且固定 t=1，
      全部候选多样性来自 SDE 动作管 u_{j,k}；置 deterministic_sde=True 即为 1-NFE 确定性收缩 ODE。
    """

    def __init__(self, condition_dim, hidden_dim=256, time_embed_dim=64,
                 sde_hidden_dim=128, sde_lookahead_dt=0.10, sde_rho=1.0,
                 sde_sigma_init=1.0, sde_gain_min=0.1, sde_gain_max=3.0,
                 sde_diffusion_mode="learned", sde_terminal_mode="jvp",
                 decoupled_critic=False, critic_dropout=0.0,
                 output_bound_mode="none", output_bound_margin=0.80):
        super().__init__()
        if sde_terminal_mode not in ("jvp", "zero_jvp"):
            raise ValueError("sde_terminal_mode must be jvp or zero_jvp")
        if output_bound_mode not in ("none", "soft_tanh"):
            raise ValueError("output_bound_mode must be none or soft_tanh")
        lattice = LatticePrimitive.get_instance()
        if (lattice.vertical_num, lattice.horizon_num, lattice.traj_num) != (3, 5, 15):
            raise ValueError("AeroSDEMeanFlowHead requires the existing 3x5 primitive grid")
        yaw, pitch = (x.flip(0).cpu() for x in lattice.getAngleLattice())
        self.register_buffer("primitive_geometry", torch.stack(
            (yaw.sin(), yaw.cos(), pitch.sin(), pitch.cos()), -1))
        self.condition_dim = int(condition_dim)
        self.acc_scale = float(cfg["acc_max_train"])
        self.pos_scale = float(2.0 * lattice.radio_range)
        self.vel_scale = float(lattice.vel_max)
        self.sde_terminal_mode = sde_terminal_mode
        self.sde_diffusion_mode = sde_diffusion_mode
        self.decoupled_critic = bool(decoupled_critic)
        self.output_bound_mode = str(output_bound_mode)
        self.output_bound_margin = float(output_bound_margin)

        self.lookahead_op = Poly5LookaheadOperator(
            duration=float(lattice.segment_time), lookahead_dt=sde_lookahead_dt)
        self.sde_tube = ActionLocalSDETubeHead(
            condition_dim=self.condition_dim,
            hidden_dim=sde_hidden_dim,
            acc_scale=self.acc_scale,
            lookahead_dt=sde_lookahead_dt,
            rho=sde_rho,
            sigma_init=sde_sigma_init,
            gain_min=sde_gain_min,
            gain_max=sde_gain_max,
            diffusion_mode=sde_diffusion_mode,
        )
        self.time_embedding = nn.Sequential(
            SinusoidalTimeEmbedding(time_embed_dim),
            nn.Linear(time_embed_dim, time_embed_dim), nn.SiLU(),
            nn.Linear(time_embed_dim, time_embed_dim),
        )
        # 输入比 AeroMeanFlowHead 多 3 维归一化早段动作提议 u_norm。
        self.shared_trunk = nn.Sequential(
            nn.Linear(self.condition_dim + 9 + 4 + 3 + time_embed_dim, hidden_dim), nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.SiLU(),
        )
        self.e_branch = nn.Linear(hidden_dim, 9)
        nn.init.zeros_(self.e_branch.weight)
        nn.init.zeros_(self.e_branch.bias)
        if self.decoupled_critic:
            self.state_transform = StateTransform()
            self.waypoint_op = Poly5WaypointOperator(duration=float(lattice.segment_time))
            self.critic_head = TrajectoryCriticHead(
                self.condition_dim, hidden_dim=hidden_dim, dropout=critic_dropout)
            self.c_branch = None
            self.safe_branch = None
        else:
            self.state_transform = None
            self.waypoint_op = None
            self.critic_head = None
            self.c_branch = nn.Linear(hidden_dim, 1)
            self.safe_branch = nn.Linear(hidden_dim, 1)

    def _tokens_and_geometry(self, condition):
        tokens = condition.flatten(2).transpose(1, 2)
        geometry = self.primitive_geometry[None].expand(len(condition), -1, -1)
        return tokens, geometry

    def sample_tube(self, condition, a0, num_samples=8, sde_noise=None,
                    deterministic=False, generator=None):
        """执行 Action-Local SDE 动作管采样，返回 mu/sigma/u/interior 等张量。"""
        tokens, geometry = self._tokens_and_geometry(condition)
        return self.sde_tube(tokens, geometry, a0, num_samples=num_samples,
                             sde_noise=sde_noise, deterministic=deterministic,
                             generator=generator)

    def _hidden(self, condition, z, t, u_action):
        """拼装 [tokens, z_eff, geometry, u_norm, t_emb] -> [B,15,K,H]。"""
        tokens, geometry = self._tokens_and_geometry(condition)
        shape = z.shape[:-1]
        z_eff = torch.zeros_like(z) if self.sde_terminal_mode == "zero_jvp" else z
        t_val = 1.0 if self.sde_terminal_mode == "zero_jvp" else t
        t_tensor = torch.broadcast_to(
            torch.as_tensor(t_val, device=z.device, dtype=z.dtype), (*shape, 1))
        tokens_exp = tokens.unsqueeze(2).expand(*shape, -1)
        geom_exp = geometry.unsqueeze(2).expand(*shape, -1)
        u_norm = u_action / self.acc_scale
        return self.shared_trunk(torch.cat(
            (tokens_exp, z_eff, geom_exp, u_norm, self.time_embedding(t_tensor)), dim=-1))

    def terminal(self, condition, z, t, u_action):
        """仅返回可微终端参数 g[B,15,K,9]，供 JVP 或 0-JVP 监督使用。"""
        return self.e_branch(self._hidden(condition, z, t, u_action))

    def forward(self, condition, noise, a0=None, v0=None, t=1.0, sde_noise=None,
                deterministic_sde=False, u_action=None, sde_generator=None):
        """端到端一步生成：SDE 动作管采样 u -> 条件终端 e 与成本评分 c/c_safe。

        向终点头传入 u.detach()，确保 L_trajectory / L_score 不会泄漏进 sigma_psi 导致方差坍缩；
        漂移 mu 与扩散 sigma_psi 分别由 L_drift 与 Entropy-Barrier L_diff 精确更新。
        """
        if u_action is None:
            if a0 is None:
                raise ValueError("a0 (starting reference acceleration [B,3]) is required when u_action is None")
            sde_out = self.sample_tube(
                condition, a0, num_samples=noise.shape[2], sde_noise=sde_noise,
                deterministic=deterministic_sde, generator=sde_generator)
            u_for_terminal = sde_out["u"].detach()
        else:
            sde_out = None
            u_for_terminal = u_action

        hidden = self._hidden(condition, noise, t, u_for_terminal)
        e_raw = self.e_branch(hidden)
        e_out = soft_bound_unit(e_raw, self.output_bound_margin) if self.output_bound_mode == "soft_tanh" else e_raw
        if self.critic_head is not None:
            tokens, geometry = self._tokens_and_geometry(condition)
            shape = noise.shape[:-1]
            tokens_exp = tokens.unsqueeze(2).expand(*shape, -1)
            geom_exp = geometry.unsqueeze(2).expand(*shape, -1)
            e_det = e_out.detach().clamp(-1.0, 1.0)
            phys_det = self.state_transform.pred_to_endstate_flow(e_det)
            a0_eff = (torch.zeros((condition.shape[0], 3), device=condition.device, dtype=condition.dtype)
                      if a0 is None else a0)
            v0_eff = torch.zeros_like(a0_eff) if v0 is None else v0
            waypoints = self.waypoint_op.positions_at(phys_det, v0_eff, a0_eff)
            pT, vT, aT = phys_det.split(3, dim=-1)
            phys_norm = torch.cat((pT / self.pos_scale, vT / self.vel_scale, aT / self.acc_scale), dim=-1)
            waypoints_norm = waypoints / self.pos_scale
            u_norm = u_for_terminal / self.acc_scale
            c_out, c_safe_out = self.critic_head(
                tokens_exp, geom_exp, e_det, phys_norm, waypoints_norm, u_norm)
        else:
            c_out = F.softplus(self.c_branch(hidden).squeeze(-1))
            c_safe_out = F.softplus(self.safe_branch(hidden).squeeze(-1))
        result = {
            "e": e_out,
            "e_raw": e_raw,
            "c": c_out,
            "c_safe": c_safe_out,
            "sde_u": u_for_terminal,
            "hidden": hidden,
        }
        if sde_out is not None:
            result.update({
                "sde_mu": sde_out["mu"],
                "sde_sigma": sde_out["sigma"],
                "sde_u_raw": sde_out["u"],
                "sde_interior": sde_out["interior"],
            })
        return result
