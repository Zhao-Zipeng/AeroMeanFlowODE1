"""Student 批量评测的纯 Python 配置检查与断点续测身份检查（不导入 ROS/PyTorch）。"""

import copy
import hashlib
import json
import math
from pathlib import Path
import shutil
import yaml


ROOT = Path(__file__).resolve().parents[1]


def resolve_path(value):
    path = Path(value).expanduser()
    return path.resolve() if path.is_absolute() else (ROOT / path).resolve()


def validate_student_config(cfg):
    """提前拒绝会改变实验含义、或导致缺少离线指标的配置。"""
    planner = cfg["planner"]
    if planner.get("mode") != "student":
        raise ValueError("planner.mode 必须是 student")
    # 完整训练文件或精简推理文件均包含在线权重；不需要旧 Flow 的分离权重/专家数。
    if any(key in planner for key in ("flow_checkpoint", "cost_checkpoint", "num_experts")):
        raise ValueError("Student 不使用旧 Flow/Cost 两份权重或 num_experts 配置")
    if planner.get("selection_policy", "student_min_cost") != "student_min_cost":
        raise ValueError("当前 Student 按自身 c 最小值选轨迹，不支持旧 selection_policy")
    if not isinstance(planner.get("num_samples", 8), int) or planner.get("num_samples", 8) < 1:
        raise ValueError("num_samples 必须为正整数")
    if planner.get("noise_mode", "fresh") not in ("fresh", "fixed"):
        raise ValueError("noise_mode 必须为 fresh/fixed")
    if not isinstance(planner.get("deterministic_sde", False), bool):
        raise ValueError("planner.deterministic_sde 必须为布尔值")
    for key in ("safety_cost_weight", "vertical_penalty_weight"):
        if key in planner and (not math.isfinite(float(planner[key])) or float(planner[key]) < 0):
            raise ValueError(f"planner.{key} 必须为有限非负数")
    if not isinstance(cfg["experiment"]["seed"], int) or not 0 <= cfg["experiment"]["seed"] < 2**32:
        raise ValueError("seed 必须是 [0,2**32) 的整数")
    for section, keys in {
        "flight": ("arrival_radius_m", "timeout_sec", "startup_timeout_sec", "motion_speed_threshold_mps"),
        "metrics": ("collision_radius_m", "map_wait_timeout_sec", "odom_wait_timeout_sec", "safety_hold_timeout_sec"),
        "runtime": ("preflight_timeout_sec", "preflight_stable_duration_sec", "preflight_position_tolerance_m",
                    "preflight_speed_threshold_mps"),
    }.items():
        for key in keys:
            if not math.isfinite(float(cfg[section][key])) or float(cfg[section][key]) <= 0:
                raise ValueError(f"{section}.{key} 必须是有限正数")
    for key in ("sensor_timeout_sec", "ctrl_dt_sec"):
        if key in planner and (not math.isfinite(float(planner[key])) or float(planner[key]) <= 0):
            raise ValueError(f"planner.{key} 必须为有限正数")
    for section, key in (("flight", "planner_engagement_delay_sec"), ("runtime", "inter_trial_settle_sec")):
        if not math.isfinite(float(cfg[section][key])) or float(cfg[section][key]) < 0:
            raise ValueError(f"{section}.{key} 必须非负且有限")
    retries = cfg["runtime"].get("max_preflight_retries", 0)
    if isinstance(retries, bool) or not isinstance(retries, int) or retries < 0:
        raise ValueError("runtime.max_preflight_retries 必须为非负整数")
    if not math.isfinite(float(planner.get("pitch_angle_deg", 0.))):
        raise ValueError("pitch_angle_deg 必须有限")
    height = planner.get("fixed_height_m")
    if height is not None:
        if not math.isfinite(float(height)) or height <= 0:
            raise ValueError("fixed_height_m 必须为有限正数")
        tolerance = float(cfg["metrics"].get("height_tolerance_m", .2))
        if not math.isfinite(tolerance) or tolerance <= 0:
            raise ValueError("height_tolerance_m 必须为有限正数")
        for key, default in (("height_kp",6.2),("height_kd",4.),("height_accel_limit_mps2",4.)):
            if not math.isfinite(float(planner.get(key,default))) or float(planner.get(key,default))<=0:
                raise ValueError(f"{key} 必须为有限正数")
        starts = [cfg["flight"]["start"], *[s.get("start",cfg["flight"]["start"]) for s in cfg["scenes"]]]
        if any(not math.isclose(float(p[2]),float(height),abs_tol=1.e-6)
               for p in [*starts,cfg["flight"]["goal"]]):
            raise ValueError("固定高度模式的起点和目标高度必须等于 fixed_height_m")
    if not cfg["scenes"]:
        raise ValueError("scenes 不能为空")
    identities = set()
    for scene in cfg["scenes"]:
        name, index = str(scene["name"]), scene["map_index"]
        if name in ("", ".", "..") or Path(name).name != name or not isinstance(index, int) or index < 0:
            raise ValueError(f"非法 scene/map_index: {scene}")
        if (name, index) in identities:
            raise ValueError(f"重复 scene/map: {scene}")
        identities.add((name, index))
        for vector in (scene.get("start", cfg["flight"]["start"]), cfg["flight"]["goal"]):
            if len(vector) != 3 or not all(math.isfinite(float(x)) for x in vector):
                raise ValueError("start/goal 必须为有限的 XYZ 三元组")
    # 没有录包就无法完整离线计算 OI/AJ/TL，因此正式 Student benchmark 在启动前拒绝该设置。
    if not cfg["runtime"]["record_rosbag"]:
        raise ValueError("完整批量指标要求 runtime.record_rosbag=true")
    if cfg["simulator"]["odom_topic"] not in cfg["runtime"]["rosbag_topics"]:
        raise ValueError("rosbag_topics 必须包含 simulator.odom_topic")
    if not cfg["runtime"].get("reject_existing_nodes", True):
        raise ValueError("Student 批量评测要求 reject_existing_nodes=true，防止重复控制")
    if cfg["metrics"].get("terminate_on_safety_hold", False):
        raise ValueError("Student 没有安全筛选器；输入超时悬停不能当作旧 Flow safety_hold")


def preflight_student_files(cfg, plan):
    """在启动任何飞行进程前检查地图、工作目录和原来的离线后处理工具。"""
    required = [resolve_path(cfg["simulator"]["sensor_config_template"])]
    if cfg.get("dynamic_scene"):
        dynamic = cfg["dynamic_scene"]
        scale = float(dynamic["speed_scale"])
        if not math.isfinite(scale) or scale < 0:
            raise ValueError("dynamic_scene.speed_scale 必须为有限非负数，0 表示冻结")
        scene_file = resolve_path(dynamic["scene_file"])
        scene = json.loads(scene_file.read_text())
        if scene["schema_version"] not in (1, 2):
            raise ValueError("未知动态场景格式")
        cloud = (scene_file.parent / scene["static_ply"]).resolve()
        if hashlib.sha256(cloud.read_bytes()).hexdigest() != scene["static_ply_sha256"]:
            raise ValueError("动态场景的静态地图哈希不一致")
        if any((resolve_path(cfg["simulator"]["dataset_root"]) / spec.scene /
                f"pointcloud-{spec.map_index}.ply").resolve() != cloud for spec in plan):
            raise ValueError("dynamic_scene 必须与本次 PLY 配对")
        binary = resolve_path(dynamic["sensor_binary"])
        if scene["schema_version"] == 2:
            import subprocess
            from data_process.generalization_maps.dynamic_scene.motion import load_scene
            load_scene(scene_file)
            capability = subprocess.run([str(binary), "--scene-schema"], capture_output=True, text=True, timeout=10.)
            if capability.returncode or capability.stdout.strip() != "2":
                raise ValueError("多运动场景需要新版传感器；执行 dynamic_scene/build_multimotion.sh")
        required.extend([scene_file, binary, scene_file.parent / "bag_to_csv.py"])
        command = cfg["simulator"]["sensor_command"]
        executable = (resolve_path(cfg["simulator"]["sensor_root"]) / command[0]).resolve()
        if len(command) != 1 or executable != binary:
            raise ValueError("动态场景必须使用配套 dynamic_sensor，可先执行 dynamic_scene/build.sh")
    for spec in plan:
        required.append(resolve_path(cfg["simulator"]["dataset_root"]) / spec.scene / f"pointcloud-{spec.map_index}.ply")
    postprocess = ROOT.parent / "AERO_FLOW/data_process"
    required += [postprocess / "bag_to_csv.py", postprocess / "nearest_distance_from_ply.py"]
    for path in set(required):
        if not path.is_file():
            raise FileNotFoundError(path)
    with resolve_path(cfg["simulator"]["sensor_config_template"]).open(encoding="utf-8") as stream:
        sensor = yaml.safe_load(stream)
    if not sensor.get("render_depth") or sensor["camera"].get("normalize_depth"):
        raise ValueError("Student 需要 render_depth=true 且 camera.normalize_depth=false（米制深度）")
    if not math.isclose(float(sensor["camera"]["pitch"]), float(cfg["planner"].get("pitch_angle_deg", 0.)), abs_tol=1e-6):
        raise ValueError("sensor camera.pitch 与 planner.pitch_angle_deg 不一致，请同步配置")
    for key in ("controller_root", "sensor_root"):
        if not resolve_path(cfg["simulator"][key]).is_dir():
            raise NotADirectoryError(resolve_path(cfg["simulator"][key]))
    if cfg["runtime"].get("use_rviz") and not resolve_path(cfg["runtime"]["rviz_config"]).is_file():
        raise FileNotFoundError(resolve_path(cfg["runtime"]["rviz_config"]))


def prepare_student_output(cfg, checkpoint, output, resume):
    """同一目录只允许同一权重内容/关键参数，防止 best.pt 被覆盖后混入另一模型。

    允许增大 trials_per_scene 继续采集。中途失败已写入 trials.csv 的 trial 仍算一次
    实验，不自动重试刷高成功率；Ctrl+C 的未记录 trial 则由调用方保留旧文件后重跑。
    完整训练/精简推理文件均只按字节校验和复制；由规划节点统一加载，不在此解析训练状态。
    """
    # 复制后再删非身份字段，避免清理操作反过来修改本次实际运行配置。
    identity_cfg = copy.deepcopy(cfg)
    # 旧清单未记录此字段，显式 false 与缺省配置对应同一部署模式。
    if not identity_cfg["planner"].get("deterministic_sde", False):
        identity_cfg["planner"].pop("deterministic_sde", None)
    for key in ("trials_per_scene", "resume", "output_dir"):
        identity_cfg["experiment"].pop(key, None)
    def file_hash(path):
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
        return digest.hexdigest()

    # 哈希比较文件内容而不是文件名；同名 best.pt 被训练覆盖后也会被检测出来。
    identity = {"schema_version": 3, "checkpoint_sha256": file_hash(checkpoint), "config": identity_cfg}
    if cfg["planner"].get("fixed_height_m") is not None:
        files = [ROOT/"policy/aero_flow_height.py", ROOT/"policy/aero_flow_ros_node.py",
                 ROOT/"eval/aero_moe_controller_benchmark.py"]
        identity["height_constraint_sha256"] = {str(path):file_hash(path) for path in files}
    if cfg.get("dynamic_scene"):
        scene_file = resolve_path(cfg["dynamic_scene"]["scene_file"])
        scene = json.loads(scene_file.read_text())
        files = [scene_file, scene_file.parent / scene["static_ply"],
                 resolve_path(cfg["dynamic_scene"]["sensor_binary"]),
                 scene_file.parent / "motion.py", scene_file.parent / "bag_to_csv.py",
                 resolve_path(cfg["simulator"]["sensor_config_template"])]
        identity["dynamic_artifacts_sha256"] = {str(path): file_hash(path) for path in files}
    manifest = output / "benchmark_identity.json"
    # 相同目录只能续测同一组关键条件；改 K、地图、权重或阈值应使用新输出目录。
    if manifest.is_file():
        previous = json.loads(manifest.read_text(encoding="utf-8"))
        if previous != identity:
            raise ValueError("输出目录的权重内容或评测参数不同；请指定新的 --output-dir，不能混合续测")
        if not resume:
            raise ValueError("输出目录已有实验；使用 --resume 或新的 --output-dir")
    elif output.exists() and any(output.iterdir()):
        raise ValueError("输出目录非空且缺少实验身份记录；请使用新的 --output-dir")
    output.mkdir(parents=True, exist_ok=True)
    manifest.write_text(json.dumps(identity, indent=2, ensure_ascii=False), encoding="utf-8")
    # 每批保存一份冻结副本。即使训练在后续试验之间更新 best.pt，本批仍使用同一模型。
    # 后续每轮读取这个副本，即使后台训练继续更新原 best.pt，本批使用的模型仍保持不变。
    snapshot = output / "checkpoint_snapshot.pt"
    if not snapshot.exists():
        temporary = output / "checkpoint_snapshot.pt.tmp"
        shutil.copyfile(checkpoint, temporary)
        if file_hash(temporary) != identity["checkpoint_sha256"]:
            raise ValueError("复制时源权重发生变化，请改用不可变 epoch/best_step 快照")
        temporary.replace(snapshot)
    elif file_hash(snapshot) != identity["checkpoint_sha256"]:
        raise ValueError("评测权重副本校验失败；请使用新的输出目录，不覆盖已有实验")
    (output / "effective_config.json").write_text(
        json.dumps({"checkpoint": str(checkpoint), **cfg}, indent=2, ensure_ascii=False), encoding="utf-8")
    return snapshot
