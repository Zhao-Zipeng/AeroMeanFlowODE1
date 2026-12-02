import torch
import numpy as np
from config.config import cfg
from policy.primitive import LatticePrimitive


# 坐标阅读约定：primitive 是各个候选方向的局部系；body 是统一规划局部系；world 是地图系。
# 网络 raw e 的前三维是方向偏移/半径参数，只有解码后的前三维才是 px/py/pz。
class StateTransform:
    def __init__(self):
        self.lattice_primitive = LatticePrimitive.get_instance()
        self.goal_length = cfg['goal_length']

    def pred_to_endstate(self, endstate_pred: torch.Tensor) -> torch.Tensor:
        """
            Transform the predicted state to the body frame (Original prediction → Primitive frame → Body frame).
            endstate_pred: [batch; px py pz vx vy vz ax ay az; primitive_v; primitive_h]
            :return [batch; px py pz vx vy vz ax ay az; primitive_v; primitive_h] in body frame
        """
        B, N = endstate_pred.shape[0], endstate_pred.shape[2] * endstate_pred.shape[3]

        # [B, 9, 3, 5] -> [B, 3, 5, 9] -> [B, 15, 9]
        endstate_pred = endstate_pred.permute(0, 2, 3, 1).reshape(B, N, 9)

        # 获取 lattice angle 和 rotation (.flip: 由于lattice和grid的顺序相反)
        yaw, pitch = self.lattice_primitive.getAngleLattice()  # [15]
        yaw = yaw.to(endstate_pred).flip(0)[None, :].expand(B, -1)  # [B, 15]
        pitch = pitch.to(endstate_pred).flip(0)[None, :].expand(B, -1)  # [B, 15]
        Rbp = self.lattice_primitive.getRotation().to(endstate_pred).flip(0)  # [15, 3, 3]
        Rbp = Rbp[None, :, :, :].expand(B, -1, -1, -1)  # [B, 15, 3, 3]

        # 归一化偏移乘以 lattice 的角度尺度，再与该 primitive 的中心角相加。
        delta_yaw = endstate_pred[:, :, 0] * self.lattice_primitive.yaw_diff  # [B, 15]
        delta_pitch = endstate_pred[:, :, 1] * self.lattice_primitive.pitch_diff
        # radio 是代码沿用的半径变量名；e2 从 [-1,1] 映射到 [0,2*radio_range]。
        radio = (endstate_pred[:, :, 2] + 1.0) * self.lattice_primitive.radio_range

        # 用偏航角、俯仰角和半径转为笛卡尔位置，位置已经在统一 body 系中。
        cos_pitch = torch.cos(pitch + delta_pitch)
        endstate_x = cos_pitch * torch.cos(yaw + delta_yaw) * radio
        endstate_y = cos_pitch * torch.sin(yaw + delta_yaw) * radio
        endstate_z = torch.sin(pitch + delta_pitch) * radio
        endstate_p = torch.stack([endstate_x, endstate_y, endstate_z], dim=-1)  # [B, 15, 3]

        # vel / acc
        # 速度/加速度先恢复单位，再经 Rbp 从 primitive 旋转到 body；位置不需要重复做这次旋转。
        endstate_vp = endstate_pred[:, :, 3:6] * self.lattice_primitive.vel_max  # [B, 15, 3]
        endstate_ap = endstate_pred[:, :, 6:9] * self.lattice_primitive.acc_max  # [B, 15, 3]

        # v/a 变换到 body frame
        endstate_vb = torch.matmul(Rbp, endstate_vp.unsqueeze(-1)).squeeze(-1)  # [B, 15, 3]
        endstate_ab = torch.matmul(Rbp, endstate_ap.unsqueeze(-1)).squeeze(-1)

        # 输出九维物理量按 [px,py,pz,vx,vy,vz,ax,ay,az] 排列，不再是原始角度/半径参数。
        endstate = torch.cat([endstate_p, endstate_vb, endstate_ab], dim=-1)  # [B, 15, 9]

        endstate = endstate.permute(0, 2, 1).reshape(B, 9, 3, 5)  # [B, 9, 3, 5]
        return endstate

    def pred_to_endstate_flow(self, endstate_pred: torch.Tensor) -> torch.Tensor:
        """[B,15,K,9] normalized grid parameters -> body-frame [pT,vT,aT]."""
        lattice = self.lattice_primitive
        if (lattice.vertical_num, lattice.horizon_num, lattice.traj_num) != (3, 5, 15):
            raise ValueError("Flow requires the existing 3x5 primitive grid")
        if (endstate_pred.ndim != 4 or endstate_pred.shape[1] != 15
                or endstate_pred.shape[-1] != 9 or endstate_pred.shape[2] < 1):
            raise ValueError("endstate_pred must have shape [B,15,K,9], K >= 1")
        if not torch.isfinite(endstate_pred).all():
            raise FloatingPointError("Non-finite normalized terminal parameters")
        batch, _, samples, _ = endstate_pred.shape
        # Fold K into the batch; the original transform alone owns the lattice flip.
        # 多噪声适配的关键：将 K 折进 batch，复用原来只支持每位置一条候选的解码。
        # [B,15,K,9] -> [B,K,9,15] -> [B*K,9,3,5]，不改变 primitive 的空间顺序。
        grid = endstate_pred.clamp(-1, 1).permute(0, 2, 3, 1).reshape(batch * samples, 9, 3, 5)
        physical = self.pred_to_endstate(grid)
        # 解码完再把 K 从 batch 拆出来，恢复与 Student 输出对应的 [B,15,K,9]。
        physical = physical.reshape(batch, samples, 9, 15).permute(0, 3, 1, 2).contiguous()
        if not torch.isfinite(physical).all():
            raise FloatingPointError("Non-finite physical terminal states")
        return physical

    def pred_to_endstate_cpu(self, endstate_pred: np.ndarray, lattice_id: torch.Tensor) -> np.ndarray:
        """
            Used during test:
            Numpy version of pred_to_endstate() on CPU (used in test, x10 times faster than torch on CUDA)
            :return [B; px py pz vx vy vz ax ay az] in body frame
        """
        delta_yaw = endstate_pred[:, 0] * self.lattice_primitive.yaw_diff
        delta_pitch = endstate_pred[:, 1] * self.lattice_primitive.pitch_diff
        radio = (endstate_pred[:, 2] + 1.0) * self.lattice_primitive.radio_range

        yaw, pitch = self.lattice_primitive.getAngleLattice(lattice_id)
        yaw, pitch = yaw.cpu().numpy(), pitch.cpu().numpy()
        endstate_x = np.cos(pitch + delta_pitch) * np.cos(yaw + delta_yaw) * radio
        endstate_y = np.cos(pitch + delta_pitch) * np.sin(yaw + delta_yaw) * radio
        endstate_z = np.sin(pitch + delta_pitch) * radio
        endstate_p = np.stack((endstate_x, endstate_y, endstate_z), axis=1)

        endstate_vp = endstate_pred[:, 3:6] * self.lattice_primitive.vel_max
        endstate_ap = endstate_pred[:, 6:9] * self.lattice_primitive.acc_max

        Rpb = self.lattice_primitive.getRotation(lattice_id).cpu().numpy()
        endstate_vb = np.matmul(Rpb, endstate_vp[:, :, np.newaxis]).squeeze(-1)
        endstate_ab = np.matmul(Rpb, endstate_ap[:, :, np.newaxis]).squeeze(-1)

        return np.concatenate((endstate_p, endstate_vb, endstate_ab), axis=1)


    def prepare_input(self, obs):
        """
            Transform the observation to the primitive frame (Body frame → Primitive frame → Body frame).
            obs: [batch; vx, vy, yz, ax, ay, az, gx, gy, gz] in body frame
            :return [batch; vx, vy, yz, ax, ay, az, gx, gy, gz; primitive_v; primitive_h] in primitive frame
        """
        B, N = obs.shape[0], self.lattice_primitive.traj_num

        # 获取所有 Rbp 并倒序排列 (由于lattice和grid的顺序相反)
        Rbp_all = self.lattice_primitive.getRotation().to(obs).flip(0)  # shape: [N, 3, 3]

        # 将九维状态分成三行 [v,a,g]；每一行都是一个三维向量，不是一个旋转矩阵。
        obs = obs.view(B, 3, 3)  # [B, 3, 3]

        # 扩展 obs 和 Rbp 到 [B, N, 3, 3]
        obs_exp = obs[:, None, :, :].expand(B, N, 3, 3)
        Rbp_exp = Rbp_all[None, :, :, :].expand(B, N, 3, 3)

        # 执行批量坐标变换
        # 行向量乘 Rbp 等价于列向量乘 Rbp.T：将同一观测转到 15 个 primitive 的坐标系。
        transformed = torch.matmul(obs_exp, Rbp_exp)  # [B, N, 3, 3]
        
        transformed_flat = transformed.view(B, N, 9)  # [B, N, 9]
        out = transformed_flat.permute(0, 2, 1).contiguous()  # [B, 9, N]
        out = out.view(B, 9, self.lattice_primitive.vertical_num, self.lattice_primitive.horizon_num)  # [B, 9, V, H]
        return out

    def unnormalize_obs(self, vel_acc):
        vel_acc[:, 0:3] = vel_acc[:, 0:3] * self.lattice_primitive.vel_max
        vel_acc[:, 3:6] = vel_acc[:, 3:6] * self.lattice_primitive.acc_max
        return vel_acc

    # 此函数原地修改传入张量；需要保留物理量计算真实代价时，调用方必须先 clone。
    def normalize_obs(self, vel_acc_goal):
        vel_acc_goal[:, 0:3] = vel_acc_goal[:, 0:3] / self.lattice_primitive.vel_max
        vel_acc_goal[:, 3:6] = vel_acc_goal[:, 3:6] / self.lattice_primitive.acc_max

        # Clamp the goal direction to unit length
        # 目标远于 goal_length 时只保留单位方向；较近时按 goal_length 缩放，保留近距离信息。
        goal_norm = vel_acc_goal[:, 6:9].norm(dim=1, keepdim=True)
        vel_acc_goal[:, 6:9] = vel_acc_goal[:, 6:9] / goal_norm.clamp(min=self.goal_length)
        return vel_acc_goal


def rotate_body2world(rot_wb, pos_b):
    """
    Rotate pos_b from body frame to world frame using quaternion q_wb.
    rot_wb: (..., 3, 3)
    pos_b: (..., 3)
    """
    pos_w = torch.matmul(rot_wb, pos_b.unsqueeze(-1)).squeeze(-1)
    return pos_w


def transform_body2world(rot_wb, t_w, pos_b):
    """
    Transform pos_b from body frame to world frame using quaternion q_wb and t_w.
    rot_wb: (..., 3, 3)
    t_w: (..., 3)
    pos_b: (..., 3)
    """
    return rotate_body2world(rot_wb, pos_b) + t_w


# 相对位置既要旋转又要加世界位置；速度/加速度只旋转，不能额外加位置平移。
def state_body2world(pos_w, rot_wb, pos_b, vel_b, acc_b):
    pos_b = transform_body2world(rot_wb, pos_w, pos_b)
    vel_b = rotate_body2world(rot_wb, vel_b)
    acc_b = rotate_body2world(rot_wb, acc_b)
    return pos_b, vel_b, acc_b


if __name__ == '__main__':
    CoordTransform = StateTransform()
