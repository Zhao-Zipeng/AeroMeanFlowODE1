"""ROS Student 的轻量全帧统计：常量内存、不采样终端日志、不影响轨迹选择。

只对成功完成并接受的规划帧统计 OOR/耗时；失败帧单独计数。
control ticks 是实际执行回调并发布对应指令的次数，不是假设 50 Hz 推算的时长。
"""

import json
from pathlib import Path


class PlannerStatistics:
    def __init__(self):
        self.frames = self.oor = self.failures = 0
        self.infer_sum = self.infer_max = self.callback_sum = self.callback_max = 0.
        self.controls = {key: 0 for key in ("active", "input_hold", "arrived_hold", "waiting_goal",
                                          "publisher_conflict")}

    def record(self, raw_oor, inference_ms, callback_ms):
        # 每次 record 对应一帧成功且被接受的规划，不是一次 trial，也不是一次控制 timer。
        self.frames += 1
        # 只要选中候选任一 raw 参数越界，该帧记 1；九个维度越界也只记一帧。
        self.oor += int(bool(raw_oor))
        self.infer_sum += inference_ms
        self.infer_max = max(self.infer_max, inference_ms)
        self.callback_sum += callback_ms
        self.callback_max = max(self.callback_max, callback_ms)

    # mean 是本轮已记录帧的算术平均；max 是本轮最慢帧。没有帧时输出 None，不伪装成 0 ms。
    def snapshot(self):
        return {
            "frames": self.frames,
            "selected_raw_oor_frames": self.oor,
            "selected_raw_oor_ratio": self.oor / self.frames if self.frames else None,
            "inference_ms_mean": self.infer_sum / self.frames if self.frames else None,
            "inference_ms_max": self.infer_max if self.frames else None,
            "callback_ms_mean": self.callback_sum / self.frames if self.frames else None,
            "callback_ms_max": self.callback_max if self.frames else None,
            "planning_failures": self.failures,
            "active_control_ticks": self.controls["active"],
            **{f"{key}_ticks": count for key, count in self.controls.items() if key != "active"},
        }

    def write(self, path, metadata):
        """同目录临时文件原子替换；进程被中断时至多丢失最近一秒，不留下半个 JSON。"""
        path = Path(path).expanduser()
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(path.name + ".tmp")
        temporary.write_text(json.dumps({**metadata, **self.snapshot()}, indent=2, allow_nan=False), encoding="utf-8")
        # 同目录重命名后读者才看见完整新文件；不需要把每帧耗时列表永久留在内存。
        temporary.replace(path)
