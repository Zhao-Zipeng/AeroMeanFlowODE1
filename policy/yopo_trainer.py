"""
Training Strategy
supervised learning, imitation learning, testing, rollout
"""
import os
import time
import atexit
from torch.nn import functional as F
from rich.progress import Progress
from torch.utils.data import DataLoader
import wandb

from policy.yopo_network_moe import YopoNetworkMoEV2, YopoNetworkMoE
from config.config import cfg
from loss.loss_function import YOPOLoss
from policy.yopo_network import YopoNetwork
from policy.yopo_dataset import YOPODataset
from policy.state_transform import *
from loss.loss import LossComputer

class YopoTrainer:
    def __init__(
            self,
            robust=True,
            alpha=0.2,
            generalization_adjustment="0.0",
            robust_step_size=0.01,
            use_normalized_loss=True,
            btl=True,
            gamma=0.1,
            minimum_variational_weight=0,
            learning_rate=0.001,
            batch_size=32,
            loss_weight=[],
            run_dir=None,
            wandb_project="AERO",
            wandb_entity=None,
            wandb_run_name=None,
            wandb_mode="online",
            wandb_config=None,
            checkpoint_path=None,
            save_on_exit=False,
            max_samples_train = 90000,
            max_samples_valid = 9000,
            num_experts = 4,
            gpu_id = 0
    ):
        if torch.cuda.is_available():
            self.device = torch.device(f"cuda:{gpu_id}")
        else:
            self.device = torch.device("cpu")
        
        self.max_samples_train = max_samples_train
        self.max_samples_valid = max_samples_valid
        self.batch_size = batch_size
        self.max_grad_norm = 0.1
        # self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.loss_weight = loss_weight
        if save_on_exit: self._exit_func = atexit.register(self.save_model)
        # logger
        self.progress_log = Progress()
        self.run_dir = self.get_next_run_path(run_dir)
        self.wandb_run = wandb.init(
            project=wandb_project,
            entity=wandb_entity,
            name=wandb_run_name or os.path.basename(self.run_dir),
            dir=self.run_dir,
            mode=wandb_mode,
            config=wandb_config or {},
        )
        wandb.define_metric("train/step")
        wandb.define_metric("train/*", step_metric="train/step")
        wandb.define_metric("detail/*", step_metric="train/step")
        wandb.define_metric("epoch")
        wandb.define_metric("eval/*", step_metric="epoch")
        # params
        self.traj_num = cfg['traj_num']

        # network
        print("Loading network...")
        
        print("num_experts:", num_experts)
        self.num_experts = num_experts

        # self.policy = YopoNetwork()
        # self.policy = YopoNetworkMoE(
        #             observation_dim=9,
        #             output_dim=10,
        #             hidden_state=64,
        #             num_experts=self.num_experts,      # 从4个专家开始
        #             k_experts=2,        # Top-2激活
        #             use_moe=True,
        #         )
        self.policy = YopoNetworkMoEV2(
                observation_dim=9,
                output_dim=10,
                hidden_state=64,
                num_experts=self.num_experts,
                k_experts=2,
            )
        self.policy = self.policy.to(self.device)
        try:
            state_dict = torch.load(checkpoint_path, weights_only=True)
            self.policy.load_state_dict(state_dict)
            print("Checkpoint ", checkpoint_path, " loaded successfully")
        except FileNotFoundError:
            print("Training from scratch")

        # loss
        self.yopo_loss = YOPOLoss()

        # optimizer
        self.optimizer = torch.optim.AdamW(self.policy.parameters(), lr=learning_rate, fused=True)
        print("Network Loaded! Loading Dataset...")

        # dataset
        train_dataset = YOPODataset(mode='train', max_samples_train=self.max_samples_train, sample_seed=42)
        valid_dataset = YOPODataset(mode='valid', max_samples_valid=self.max_samples_valid)
        self.train_dataloader = DataLoader(train_dataset, batch_size=self.batch_size, shuffle=True, num_workers=4, pin_memory=True)
        self.val_dataloader = DataLoader(valid_dataset, batch_size=self.batch_size, shuffle=False, num_workers=4, pin_memory=True)

        val_dataset_info = valid_dataset.per_env_counts
        counts = torch.asarray([x[2] for x in val_dataset_info]).to(self.device)
        group_frac = torch.asarray([x / torch.sum(counts) for x in counts]).to(self.device)
        valid_group_stats = {
            'n_groups': len(val_dataset_info),
            'group_counts': counts,
            'group_frac': group_frac
        }

        train_dataset_info = train_dataset.per_env_counts
        counts = torch.asarray([x[2] for x in train_dataset_info]).to(self.device)
        group_frac = torch.asarray([x / torch.sum(counts) for x in counts]).to(self.device)
        train_group_stats = {
            'n_groups': len(train_dataset_info),
            'group_counts': counts,
            'group_frac': group_frac
        }
        
        adjustments = [float(c) for c in generalization_adjustment.split(',')]
        assert len(adjustments) in (1, train_group_stats['n_groups'])
        if len(adjustments) == 1:
            adjustments = np.array(adjustments * train_group_stats['n_groups'])
        else:
            adjustments = np.array(adjustments)
        
        self.loss_computer = LossComputer(
            is_robust=robust,
            group_stats=train_group_stats,
            alpha=alpha,
            gamma=gamma,
            adj=adjustments,
            step_size=robust_step_size,
            normalize_loss=use_normalized_loss,
            btl=btl,
            min_var_weight=minimum_variational_weight,
            device=self.device)
        
        self.val_loss_computer = LossComputer(
                is_robust=robust,
                group_stats=valid_group_stats,
                step_size=robust_step_size,
                alpha=alpha,
                device=self.device)


        print("Dataset Loaded!")

    def train(self, epoch, save_interval=None):
        try:
            with self.progress_log:
                total_progress = self.progress_log.add_task("Training", total=epoch)
                for self.epoch_i in range(epoch):
                    self.policy.train()
                    self.train_one_epoch(self.epoch_i, total_progress)
                    self.policy.eval()
                    with torch.no_grad():
                        self.eval_one_epoch(self.epoch_i)
                    if save_interval is not None and (self.epoch_i + 1) % save_interval == 0:
                        self.progress_log.console.log("Saving model...")
                        policy_path = os.path.join(self.run_dir, "epoch{}.pth".format(self.epoch_i + 1))
                        torch.save(self.policy.state_dict(), policy_path)
                self.progress_log.console.log("Train YOPO Finish!")
                self.progress_log.remove_task(total_progress)
        finally:
            self.wandb_run.finish()

    def train_one_epoch(self, epoch: int, total_progress):
        one_epoch_progress = self.progress_log.add_task(f"Epoch: {epoch}", total=len(self.train_dataloader))
        inspect_interval = max(1, len(self.train_dataloader) // 16)
        # start_time = time.time()
        losses, traj_losses, score_losses, smooth_losses, safety_losses, goal_losses, start_time = [], [], [], [], [], [], time.time()
        for step, (depth, pos, rot, obs_b, map_id) in enumerate(self.train_dataloader):  # obs: body frame
            if depth.shape[0] != self.batch_size:  continue  # batch size == number of env

            self.optimizer.zero_grad()


            trajectory_loss, score_loss, smooth_cost, safety_cost, goal_cost = self.forward_and_compute_loss(depth, pos, rot, obs_b, map_id)
            loss_totle = self.loss_weight[0] * trajectory_loss + self.loss_weight[1] * score_loss

            # loss = self.loss_computer.loss(loss_totle.mean(dim=1), map_id[:, 0].to(self.device))
            loss = loss_totle.mean()

            loss.backward()
            self.optimizer.step()
            
            losses.append(loss.item())
            traj_losses.append(trajectory_loss.mean().item())
            score_losses.append(score_loss.mean().item())
            smooth_losses.append(self.loss_weight[0] * smooth_cost.item())
            safety_losses.append(self.loss_weight[0] * safety_cost.item())
            goal_losses.append(self.loss_weight[0] * goal_cost.item())

            if step % inspect_interval == inspect_interval - 1:
                batch_fps = inspect_interval / (time.time() - start_time)
                # self.progress_log.console.log(f"Epoch: {epoch}, Loss: {loss.item():.3g}, Traj Loss: {np.mean(traj_losses):.3g}, Score Loss: {np.mean(score_losses):.3g} , FPS: {batch_fps:.1f}")
                self.progress_log.console.log(f"Epoch: {epoch}, Loss: {np.mean(losses):.3g}, Traj Loss: {np.mean(traj_losses):.3g}, Score Loss: {np.mean(score_losses):.3g} , FPS: {batch_fps:.1f}")
                global_step = epoch * len(self.train_dataloader) + step
                wandb.log({
                    "train/step": global_step,
                    "train/epoch": epoch + 1,
                    "train/loss": np.mean(losses),
                    "train/trajectory_loss": np.mean(traj_losses),
                    "train/score_loss": np.mean(score_losses),
                    "train/batch_fps": batch_fps,
                    "detail/smooth_loss": np.mean(smooth_losses),
                    "detail/safety_loss": np.mean(safety_losses),
                    "detail/goal_loss": np.mean(goal_losses),
                })
                losses, traj_losses, score_losses, smooth_losses, safety_losses, goal_losses, start_time = [] ,[], [], [], [], [], time.time()

                # start_time = time.time()

            self.progress_log.update(one_epoch_progress, advance=1)
            self.progress_log.update(total_progress, advance=1 / len(self.train_dataloader))

        self.progress_log.remove_task(one_epoch_progress)

    @torch.inference_mode()
    def eval_one_epoch(self, epoch: int):
        one_epoch_progress = self.progress_log.add_task(f"Eval: {epoch}", total=len(self.val_dataloader))
        losses ,traj_losses, score_losses = [], [], []
        for step, (depth, pos, rot, obs_b, map_id) in enumerate(self.val_dataloader):  # obs: body frame
            if depth.shape[0] != self.batch_size:  continue  # batch size == num of env

            
            trajectory_loss, score_loss, _, _, _ = self.forward_and_compute_loss(depth, pos, rot, obs_b, map_id)
            loss_totle = self.loss_weight[0] * trajectory_loss + self.loss_weight[1] * score_loss
            # loss = self.val_loss_computer.loss(loss_totle.mean(dim=1), map_id[:, 0].to(self.device))
            loss = loss_totle.mean()

            # traj_losses.append(self.loss_weight[0] * trajectory_loss.item())
            # score_losses.append(self.loss_weight[1] * score_loss.item())

            losses.append(loss.item())
            traj_losses.append(trajectory_loss.mean().item())
            score_losses.append(score_loss.mean().item())
            
            self.progress_log.update(one_epoch_progress, advance=1)

        # self.progress_log.console.log(f"Eval: {epoch}, Loss: {loss.item()}, Traj Loss: {np.mean(traj_losses):.3g}, Score Loss: {np.mean(score_losses):.3g} ")
        self.progress_log.console.log(f"Eval: {epoch}, Loss: {np.mean(losses)}, Traj Loss: {np.mean(traj_losses):.3g}, Score Loss: {np.mean(score_losses):.3g} ")

        wandb.log({
            "epoch": epoch + 1,
            "eval/loss": np.mean(losses),
            "eval/trajectory_loss": np.mean(traj_losses),
            "eval/score_loss": np.mean(score_losses),
        })
        self.progress_log.remove_task(one_epoch_progress)

    def forward_and_compute_loss(self, depth, pos, rot, obs_b, map_id):
        # map_id = map_id[:, 1]  # only keep environment id
        depth, pos, rot, obs_b, map_id = [x.to(self.device) for x in [depth, pos, rot, obs_b, map_id]]

        # 1. pre-process
        goal_w, start_vel_w, start_acc_w = state_body2world(pos, rot, obs_b[:, 6:9], obs_b[:, 0:3], obs_b[:, 3:6])
        start_state_w = torch.stack([pos, start_vel_w, start_acc_w], dim=1)

        # 2. forward propagation
        endstate, score = self.policy.inference(depth, obs_b)

        # 3. post-process [B, V, H, 9] -> [B*V*H, 9]
        # endstate_flat = endstate.permute(0, 2, 3, 1).reshape(self.batch_size * self.traj_num, 9)
        # score_flat = score.reshape(self.batch_size * self.traj_num)

        endstate_flat = endstate.permute(0, 2, 3, 1).reshape(len(map_id) * self.traj_num, 9)
        score_flat = score.reshape(len(map_id)* self.traj_num)

        pos_expanded = pos.repeat_interleave(self.traj_num, dim=0)  # [B*V*H, 3]
        rot_expanded = rot.repeat_interleave(self.traj_num, dim=0)  # [B*V*H, 3, 3]
        start_state_w = start_state_w.repeat_interleave(self.traj_num, dim=0)  # [B*V*H, 3, 3]
        goal_w = goal_w.repeat_interleave(self.traj_num, dim=0)  # [B*V*H, 3]

        # [B*V*H, 3] [B*V*H, 3] [B*V*H, 3]
        end_pos_w, end_vel_w, end_acc_w = state_body2world(
            pos_expanded, rot_expanded,
            endstate_flat[:, 0:3],
            endstate_flat[:, 3:6],
            endstate_flat[:, 6:9]
        )
        # [B*V*H, 3, 3]: [px, py, pz; vx, vy, vz; ax, ay, az]
        end_state_w = torch.stack([end_pos_w, end_vel_w, end_acc_w], dim=1)

        smooth_cost, safety_cost, goal_cost = self.yopo_loss(start_state_w, end_state_w, goal_w, map_id)
        # trajectory_loss = (smooth_cost + safety_cost + goal_cost).mean()
        trajectory_loss = (smooth_cost + safety_cost + goal_cost)

        score_label = (smooth_cost + safety_cost + goal_cost).clone().detach()
        # score_loss = F.smooth_l1_loss(score_flat, score_label)
        score_loss = F.smooth_l1_loss(score_flat, score_label, reduction='none')
        
        
        trajectory_loss_mat = trajectory_loss.view(len(map_id), self.traj_num)
        score_loss_mat = score_loss.view(len(map_id), self.traj_num)
        
        return trajectory_loss_mat, score_loss_mat, smooth_cost.mean(), safety_cost.mean(), goal_cost.mean()

    def save_model(self):
        if hasattr(self, "epoch_i"):
            self.progress_log.console.log("Saving model...")
            policy_path = os.path.join(self.run_dir, "epoch{}.pth".format(self.epoch_i + 1))
            torch.save(self.policy.state_dict(), policy_path)
            atexit.unregister(self._exit_func)

    def get_next_run_path(self, base_path):
        nums = [int(name.split("_")[1])
                for name in os.listdir(base_path)
                if os.path.isdir(os.path.join(base_path, name)) and name.startswith("YopoDROMoE_") and name.split("_")[1].isdigit()]
        next_n = max(nums, default=-1) + 1
        next_path = os.path.join(base_path, f"YopoDROMoE_{next_n}")
        os.makedirs(next_path, exist_ok=False)
        print("record W&B run and checkpoints to ", next_path)
        return next_path
