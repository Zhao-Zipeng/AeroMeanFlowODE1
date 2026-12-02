import os, sys
import cv2
import time
import numpy as np
import random
import hashlib
from pathlib import Path
from collections import defaultdict
from torch.utils.data import Dataset, DataLoader
from scipy.spatial.transform import Rotation as R
from sklearn.model_selection import train_test_split
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from config.config import cfg


class YOPODataset(Dataset):
    def __init__(self, mode='train', val_ratio=0.1, max_samples_train=None, max_samples_valid=None, sample_seed=0,
                 use_flow_matching=None, flow_cache_dir=None, deterministic_observations=False):
        super(YOPODataset, self).__init__()
        self.use_flow_matching = cfg['use_flow_matching'] if use_flow_matching is None else use_flow_matching
        self.deterministic_observations = deterministic_observations or self.use_flow_matching
        self.mode = mode
        self.flow_cache_dir = Path(flow_cache_dir or cfg['flow']['cache_dir'])
        self.sample_names = {}
        # 控制样本数量
        self.max_samples_train = max_samples_train
        self.max_samples_valid = max_samples_valid
        self.sample_seed = sample_seed
        # image params
        self.height = int(cfg["image_height"])
        self.width = int(cfg["image_width"])
        # ramdom state: x-direction: log-normal distribution, yz-direction: normal distribution
        self.vel_max = cfg["vel_max_train"]
        self.acc_max = cfg["acc_max_train"]
        self.vx_lognorm_mean = np.log(1 - cfg["vx_mean_unit"])
        self.vx_logmorm_sigma = np.log(cfg["vx_std_unit"])
        self.v_mean = np.array([cfg["vx_mean_unit"], cfg["vy_mean_unit"], cfg["vz_mean_unit"]])
        self.v_std = np.array([cfg["vx_std_unit"], cfg["vy_std_unit"], cfg["vz_std_unit"]])
        self.a_mean = np.array([cfg["ax_mean_unit"], cfg["ay_mean_unit"], cfg["az_mean_unit"]])
        self.a_std = np.array([cfg["ax_std_unit"], cfg["ay_std_unit"], cfg["az_std_unit"]])
        self.goal_length = cfg['goal_length']
        self.goal_pitch_std = cfg["goal_pitch_std"]
        self.goal_yaw_std = cfg["goal_yaw_std"]
        if mode == 'train': self.print_data()
    
        # dataset
        print("Loading", mode, "dataset, it may take a while...")
        base_dir = os.path.dirname(os.path.abspath(__file__))
        data_dir = os.path.join(base_dir, "../", cfg["dataset_path"])
        
        self.img_list = []
        self.map_idx = []
        self.positions = np.empty((0, 3), dtype=np.float32)
        self.quaternions = np.empty((0, 4), dtype=np.float32)

        self.env_list = []       # 环境名
        self.scene_list = []     # 子目录编号
        self.map_idx = []        # 保留兼容（见下）

        # datafolders = [f.path for f in os.scandir(data_dir) if f.is_dir()]
        # env_names = ["cave", "forest", "Pillar", "wall"]
        env_dirs = [
            d for d in sorted(os.scandir(data_dir), key=lambda e: e.name.lower())
            if d.is_dir() and not d.name.startswith(".")
        ]
        # 得到环境名称列表（保持原始大小写）
        env_names = [d.name for d in env_dirs]    # 例如 ["cave","forest","Pillar","wall"]
        env_to_id = {name.lower(): i for i, name in enumerate(env_names)}
        id_to_env = {v: k for k, v in env_to_id.items()}

        self.env_to_id = env_to_id
        self.id_to_env = id_to_env


        # 新增：为每张图记录其所属环境与场景编号
        self.sample_env_id = []      # int 标签（如 cave=0, forest=1,...）
        self.sample_env_name = []    # 字符串标签（'cave' 等）
        self.sample_scene_idx = []   # 子目录编号（0,1,2,...）
        # self.map_idx = []            # 若你下游还用它，这里保留：用 scene_idx 代替原来 data_idx

        # ===== 1) 初始化（在 __init__ 里做）=====
        self.num_envs = len(env_to_id)  # 或者你自己的环境数量
        # 外层：按 env_id 索引；内层：按 scene_idx 映射到一个列表
        self.img_grid  = [defaultdict(list) for _ in range(self.num_envs)]
        self.pos_grid  = [defaultdict(list) for _ in range(self.num_envs)]
        self.quat_grid = [defaultdict(list) for _ in range(self.num_envs)]
        self.meta_grid = [defaultdict(lambda: {"env_name": None}) for _ in range(self.num_envs)]  # 可选：存元信息
        
        # sample_img_shape = None


        # datafolders.sort(key=lambda p: os.path.basename(p).casefold())
        env_dirs = sorted(
            [e.path for e in os.scandir(data_dir) if e.is_dir()],
            key=lambda p: os.path.basename(p).casefold()
        )

        print("Datafolders:")
        for env_dir in env_dirs:
            print("    ", env_dir)


        for env_dir in env_dirs:
            scene_dirs = sorted(
            [s.path for s in os.scandir(env_dir) if s.is_dir() and os.path.basename(s.path).isdigit()],
            key=lambda p: int(os.path.basename(p))
        )
            print(f"  Scenes in {os.path.basename(env_dir)}:")
            for scene_dir in scene_dirs:
                print("      ", scene_dir)

                image_file_names = [filename
                                    for filename in os.listdir(scene_dir)
                                    if os.path.splitext(filename)[1] == '.png']
                image_file_names.sort(key=lambda x: int(x.split('.')[0].split("_")[1]))  # sort by filename to align with the label

                # image_file_names = image_file_names[:5]

                states = np.loadtxt(env_dir + f"/pose-{os.path.basename(scene_dir)}.csv", delimiter=',', skiprows=1).astype(np.float32)
                positions = states[:, 0:3]
                quaternions = states[:, 3:7]

                file_names_train, file_names_val, positions_train, positions_val, quaternions_train, quaternions_val = train_test_split(
                    image_file_names, positions, quaternions, test_size=val_ratio, random_state=0)
                # env / scene 标识
                scene_idx = int(os.path.basename(scene_dir))
                env_name = os.path.basename(env_dir).lower()
                env_id = env_to_id.get(env_name, -1)  # 默认-1表示未知环境
                if env_id < 0:
                    print(f"[WARN] Unknown env '{env_name}', skip.")
                    continue

                if mode == 'train':
                    selected_names = file_names_train
                    images = [scene_dir + "/" + filename if self.deterministic_observations else
                              cv2.imread(scene_dir + "/" + filename, -1) for filename in selected_names]
                   
                    self.img_grid[env_id][scene_idx].extend(images)
                    self.pos_grid[env_id][scene_idx].extend(positions_train.astype(np.float32))   # cur_pos 是 (N,3)；extend 会按行追加
                    self.quat_grid[env_id][scene_idx].extend(quaternions_train.astype(np.float32)) # 每个元素形如 (4,)

                elif mode == 'valid':
                    selected_names = file_names_val
                    images = [scene_dir + "/" + filename if self.deterministic_observations else
                              cv2.imread(scene_dir + "/" + filename, -1) for filename in selected_names]
                    
                    self.img_grid[env_id][scene_idx].extend(images)
                    self.pos_grid[env_id][scene_idx].extend(positions_val.astype(np.float32))   # cur_pos 是 (N,3)；extend 会按行追加
                    self.quat_grid[env_id][scene_idx].extend(quaternions_val.astype(np.float32)) # 每个元素形如 (4,)

                else:
                    raise ValueError(f"Invalid mode {mode}. Choose from 'train', 'valid'.")
                for local, filename in enumerate(selected_names):
                    self.sample_names[(env_id, scene_idx, local)] = f"{env_name}/{scene_idx}/{filename}"
                

        # ===== 3) 汇总统计并打印 =====
        total_imgs = 0
        total_pos  = 0
        total_quat = 0
        sample_img_shape = None
        self.per_env_counts = []  # (env_id, env_name, num_images_env, num_scenes_env)

        for e, scene_map in enumerate(self.img_grid):
            num_images_env = 0
            num_scenes_env = len(scene_map)
            for s, imgs in scene_map.items():
                n = len(imgs)
                num_images_env += n
                total_imgs     += n

                if sample_img_shape is None and n > 0:
                    sample_img_shape = (self.height, self.width) if self.deterministic_observations else imgs[0].shape

                p_n = len(self.pos_grid[e][s])
                q_n = len(self.quat_grid[e][s])
                total_pos  += p_n
                total_quat += q_n

                if not (n == p_n == q_n):
                    print(f"[WARN] Count mismatch at env={e}, scene={s}: imgs={n}, pos={p_n}, quat={q_n}")

            self.per_env_counts.append((e, id_to_env.get(e, str(e)), num_images_env, num_scenes_env))


                
        # ===== 2) 汇总（在 __init__ 里做）=====
        # 打印汇总
        print(f"=============== {mode.capitalize()} Data Summary ===============")
        print(f"{'Images':<12} | Count: {total_imgs:<6} | "f"Shape: {sample_img_shape if sample_img_shape is not None else 'N/A'}")
        print(f"{'Positions':<12} | Count: {total_pos:<6} | Shape: 3 (per sample)")
        print(f"{'Quaternions':<12} | Count: {total_quat:<6} | Shape: 4 (per sample)")
        print("--------------------------------------------------")
        print("Per-Env Breakdown:")
        for env_id, env_name, num_images_env, num_scenes_env in self.per_env_counts:
            print(f"  - Env {env_id:>2} ({env_name}): images={num_images_env}, scenes={num_scenes_env}")
        print("==================================================")
        print(mode.capitalize(), "data loaded!")


        # ===== 4) 构建索引映射，用于 __len__/__getitem__ =====
        self.index = []  # 每个元素是 (env_id, scene_idx, i_local)

        for env_id in range(self.num_envs):
            for scene_idx, imgs in self.img_grid[env_id].items():
                L = len(imgs)
                pL = len(self.pos_grid[env_id][scene_idx])
                qL = len(self.quat_grid[env_id][scene_idx])
                if not (L == pL == qL):
                    raise RuntimeError(
                        f"[YOPODataset] size mismatch at env={env_id}, scene={scene_idx}: "
                        f"imgs={L}, pos={pL}, quat={qL}"
                    )
                for i_local in range(L):
                    self.index.append((env_id, scene_idx, i_local))

        print(f"[YOPODataset] total samples = {len(self.index)}")
        if len(self.index) == 0:
            raise RuntimeError("[YOPODataset] empty dataset after building.")
        

        # -------- 控制样本数量（与旧版一致：对索引做随机子集）--------
        self._subsample_index_if_needed(mode)

        self._recompute_per_env_counts()



        # 可选：再打印一下最终数量
        print(f"[YOPODataset] final samples after subsample = {len(self.index)}")
        if self.use_flow_matching:
            from policy.flow_targets import read_metadata, validate_metadata
            metadata = read_metadata(self.flow_cache_dir)
            validate_metadata(metadata)
            self.flow_metadata = metadata
            split = 'val' if mode == 'valid' else mode
            known = set(metadata.get('splits', {}).get(split, []))
            for i in range(len(self)):
                sid = self.sample_id(i)
                if sid not in known or not (self.flow_cache_dir / split / f'{sid}.npz').is_file():
                    raise FileNotFoundError(f"Missing Flow target cache for {split}/{sid}; generate this exact sample first")

    def __len__(self):
        return len(self.index)

    def __getitem__(self, item):
        sample = self.get_observation(item)
        if not self.use_flow_matching:
            return sample
        from policy.flow_targets import load_target_cache, observation_fingerprint
        split = 'val' if self.mode == 'valid' else self.mode
        sid = self.sample_id(item)
        target = load_target_cache(self.flow_cache_dir / split / f'{sid}.npz', sid,
                                   observation_fingerprint(sample),
                                   self.flow_metadata['flow_target']['target_num_max'])
        img, pos, rot, obs, map_idx = sample
        return dict(depth=img, position=pos, rotation=rot, state=obs, map_id=map_idx,
                    sample_id=sid, flow_target_params=target['target_params'],
                    flow_target_weights=target['target_weights'],
                    flow_target_valid_mask=target['valid_mask'],
                    flow_primitive_valid=target['primitive_valid'],
                    num_valid_targets=target['num_valid_targets'],
                    flow_target_descriptor=target['target_descriptor'])

    def sample_id(self, item):
        name = self.sample_names[self.index[item]]
        return hashlib.sha256(name.encode('utf-8')).hexdigest()[:24]

    def get_observation(self, item):
        # ---- 1) 从索引映射定位到 grid ----
        env_id, scene_idx, i_local = self.index[item]

        img  = self.img_grid[env_id][scene_idx][i_local]
        if isinstance(img, str):
            path = img
            img = cv2.imread(path, -1)
            if img is None:
                raise FileNotFoundError(f'Cannot read depth image: {path}')
        pos  = self.pos_grid[env_id][scene_idx][i_local]
        quat = self.quat_grid[env_id][scene_idx][i_local]  # [w, x, y, z]

        # img = np.expand_dims(cv2.resize(img, (self.width, self.height), interpolation=cv2.INTER_NEAREST) / 65535.0, axis=0)
        # —— 归一化为 float32 且 [0,1] —— #
        img = cv2.resize(img, (self.width, self.height), interpolation=cv2.INTER_NEAREST)
        # 直接用 np.divide 指定输出 dtype（避免中间变成 float64）
        img = np.divide(img, 65535, dtype=np.float32)
        img = img[None, ...]  # 等价于 np.expand_dims(..., 0)


        # ---- 2) 原有的随机状态/坐标变换逻辑 ----
        rng = np.random
        if self.deterministic_observations:
            key = f"{self.sample_id(item)}:{cfg['flow_target']['observation_seed']}"
            seed = int(hashlib.sha256(key.encode()).hexdigest()[:8], 16)
            rng = np.random.RandomState(seed)
        vel_b, acc_b = self._get_random_state(rng)

        # scipy 期望 [x, y, z, w]，把 wxyz 变成 xyzw
        R_WB = R.from_quat([quat[1], quat[2], quat[3], quat[0]])
        euler_angles = R_WB.as_euler('ZYX', degrees=False)     # [yaw, pitch, roll]
        R_wB = R.from_euler('ZYX', [0, euler_angles[1], euler_angles[2]], degrees=False)

        goal_w = self._get_random_goal(rng)
        goal_b = R_wB.inv().apply(goal_w)

        random_obs = np.hstack((vel_b, acc_b, goal_b)).astype(np.float32)
        rot_wb = R_WB.as_matrix().astype(np.float32)

        # 末尾返回时：
        map_idx = np.array([env_id, scene_idx, i_local], dtype=np.int32)  # 建议用数组，易堆叠
        return img, np.asarray(pos, dtype=np.float32), rot_wb, random_obs, map_idx


    def _get_random_state(self, rng=None):
        rng = np.random if rng is None else rng
        while True:
            vel = self.vel_max * (self.v_mean + self.v_std * rng.randn(3))
            right_skewed_vx = -1
            while right_skewed_vx < 0:
                right_skewed_vx = self.vel_max * rng.lognormal(mean=self.vx_lognorm_mean, sigma=self.vx_logmorm_sigma, size=None)
                right_skewed_vx = -right_skewed_vx + 1.2 * self.vel_max  # * 1.2 to ensure v_max can be sampled
            vel[0] = right_skewed_vx
            if np.linalg.norm(vel) < 1.2 * self.vel_max:  # avoid outliers
                break

        while True:
            acc = self.acc_max * (self.a_mean + self.a_std * rng.randn(3))
            if np.linalg.norm(acc) < 1.2 * self.acc_max:  # avoid outliers
                break
        return vel, acc
    

    def _recompute_per_env_counts(self):
        from collections import defaultdict
        env_counts = defaultdict(int)     # 样本数
        scene_sets = defaultdict(set)     # 出现过的 scene 数

        for env_id, scene_idx, _ in self.index:   # 注意：基于“子采样后”的 index
            env_counts[env_id] += 1
            scene_sets[env_id].add(scene_idx)

        self.per_env_counts = []
        for e in range(self.num_envs):
            num_images_env = env_counts.get(e, 0)
            num_scenes_env = len(scene_sets[e])
            self.per_env_counts.append(
                (e, self.id_to_env.get(e, str(e)), num_images_env, num_scenes_env)
            )


    

    def _subsample_index_if_needed(self, mode: str):
        # 目标样本数
        if mode == 'train':
            target = self.max_samples_train
        elif mode == 'valid':
            target = self.max_samples_valid
        else:
            target = None

        if target is None:
            return  # 不限制

        n = len(self.index)
        k = int(min(max(0, target), n))  # 保护一下边界

        if k == 0:
            raise RuntimeError("[YOPODataset] target sample size is 0.")
        if k == n:
            print(f"[YOPODataset] keep all {n} samples (no downsampling).")
            return

        rng = np.random.RandomState(self.sample_seed)
        sel = rng.choice(n, size=k, replace=False)
        # sel.sort()  # 可选：保持稳定顺序，便于可复现实验

        self.index = [self.index[i] for i in sel]
        print(f"[YOPODataset] downsampled {mode}: {n} -> {k}")
        n0 = sum(1 for a, _, _ in self.index if a == 0)
        n1 = sum(1 for a, _, _ in self.index if a == 1)
        n2 = sum(1 for a, _, _ in self.index if a == 2)
        print('env_id=0:', n0, ' env_id=1:', n1, 'env_id=2:', n2)


        # buckets = defaultdict(list)
        # for t in self.index:              # t = (env_id, scene_idx, i_local)
        #     buckets[t[0]].append(t)
        # m = min(len(v) for v in buckets.values())      # 每类取最少那类的数量
        # balanced_index = [x for k, v in buckets.items() for x in random.sample(v, m)]
        # self.index = balanced_index


    def _get_random_goal(self, rng=None):
        rng = np.random if rng is None else rng
        goal_pitch_angle = rng.normal(0.0, self.goal_pitch_std)
        goal_yaw_angle = rng.normal(0.0, self.goal_yaw_std)
        goal_pitch_angle, goal_yaw_angle = np.radians(goal_pitch_angle), np.radians(goal_yaw_angle)
        goal_w_dir = np.array([np.cos(goal_yaw_angle) * np.cos(goal_pitch_angle),
                               np.sin(goal_yaw_angle) * np.cos(goal_pitch_angle), np.sin(goal_pitch_angle)])
        # 10% probability to generate a nearby goal (× goal_length is actual length)
        random_near = rng.rand()
        if random_near < 0.1:
            goal_w_dir = random_near * 10 * goal_w_dir
        return self.goal_length * goal_w_dir

    def print_data(self):
        import scipy.stats as stats
        # 计算Vx 5% ~ 95% 区间
        p5 = self.vel_max * np.exp(stats.norm.ppf(0.05, loc=self.vx_lognorm_mean, scale=self.vx_logmorm_sigma))
        p95 = self.vel_max * np.exp(stats.norm.ppf(0.95, loc=self.vx_lognorm_mean, scale=self.vx_logmorm_sigma))

        v_lower = self.vel_max * (self.v_mean - 2 * self.v_std)
        v_upper = self.vel_max * (self.v_mean + 2 * self.v_std)
        v_lower[0] = max(-p95 + 1.2 * self.vel_max, 0)
        v_upper[0] = -p5 + 1.2 * self.vel_max

        a_lower = self.acc_max * (self.a_mean - 2 * self.a_std)
        a_upper = self.acc_max * (self.a_mean + 2 * self.a_std)

        print("----------------- Sampling State --------------------")
        print("| X-Y-Z | Vel 95% Range(m/s)  | Acc 95% Range(m/s2) |")
        print("|-------|---------------------|---------------------|")
        for i in range(3):
            print(f"|  {i:^4} | {v_lower[i]:^9.1f}~{v_upper[i]:^9.1f} |"
                  f" {a_lower[i]:^9.1f}~{a_upper[i]:^9.1f} |")
        print("-----------------------------------------------------")
        print(f"| Goal Pitch 90% (deg)        | {-self.goal_pitch_std * 2:^9.1f}~{self.goal_pitch_std * 2:^9.1f} |")
        print(f"| Goal Yaw   90% (deg)        | {-self.goal_yaw_std * 2:^9.1f}~{self.goal_yaw_std * 2:^9.1f} |")
        print("-----------------------------------------------------")

    def plot_sample_distribution(self):
        import matplotlib.pyplot as plt
        # ===== 采样 =====
        N = 10000
        goals = np.array([self._get_random_goal() for _ in range(N)])
        states = np.array([self._get_random_state() for _ in range(N)])
        vels = np.stack([s[0] for s in states])
        accs = np.stack([s[1] for s in states])

        x, y, z = goals[:, 0], goals[:, 1], goals[:, 2]
        yaw = np.degrees(np.arctan2(y, x))  # 水平角 [-180, 180]
        pitch = np.degrees(np.arctan2(z, np.sqrt(x ** 2 + y ** 2)))  # 垂直角 [-90, 90]

        fig, axs = plt.subplots(3, 3, figsize=(15, 10))

        # Goal方向角分布
        axs[0, 0].hist(yaw, bins=180)
        axs[0, 0].set_title("Goal Yaw Distribution")
        axs[0, 0].set_xlabel("Yaw (deg)")
        axs[0, 0].set_xlim([-60, 60])
        axs[0, 0].grid(True)

        axs[0, 1].hist(pitch, bins=90)
        axs[0, 1].set_title("Goal Pitch Distribution")
        axs[0, 1].set_xlabel("Pitch (deg)")
        axs[0, 1].set_xlim([-60, 60])
        axs[0, 1].grid(True)

        # Goal往图像投影分布(未考虑机体旋转)
        axs[0, 2].scatter(yaw, pitch, s=2, alpha=0.3)
        axs[0, 2].set_title("Goal Distribution in Image")
        axs[0, 2].set_xlabel("Yaw (deg)")
        axs[0, 2].set_ylabel("Pitch (deg)")
        axs[0, 2].set_xlim([-45, 45])
        axs[0, 2].set_ylim([-30, 30])
        axs[0, 2].grid(True)

        # Velocity分布
        for i, name in enumerate(['Vx', 'Vy', 'Vz']):
            axs[1, i].hist(vels[:, i], bins=100)
            axs[1, i].set_title(f"Velocity {name}")
            axs[1, i].grid(True)

        # Acceleration分布
        for i, name in enumerate(['Ax', 'Ay', 'Az']):
            axs[2, i].hist(accs[:, i], bins=100)
            axs[2, i].set_title(f"Acceleration {name}")
            axs[2, i].grid(True)

        plt.tight_layout()
        plt.show()


if __name__ == '__main__':
    dataset = YOPODataset()
    dataset.plot_sample_distribution()
    data_loader = DataLoader(dataset, batch_size=32, shuffle=True, num_workers=4)

    start = time.time()
    for epoch in range(1):
        last = time.time()
        for i, (depth, pos, quat, obs, id) in enumerate(data_loader):
            pass
    end = time.time()

    print("加载1个epoch总耗时：", end - start)
