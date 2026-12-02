import os
from ruamel.yaml import YAML


# Global Configuration Management
class Config:
    def __init__(self):
        base_dir = os.path.dirname(os.path.abspath(__file__))
        # 全局物理/轨迹配置也被 AERO-Flow 复用；读取后立即关闭，避免未关闭文件的警告。
        with open(os.path.join(base_dir, "traj_opt.yaml"), 'r', encoding="utf-8") as stream:
            self._data = YAML().load(stream)
        # 下列派生值绑定 StateTransform/YOPOLoss 与 Target V2，不能只改训练端而沿用旧标签。
        self._data["train"] = True
        self._data["goal_length"] = 2.0 * self._data['radio_range']
        self._data["sgm_time"] = 2 * self._data["radio_range"] / self._data["vel_max_train"]
        self._data["traj_num"] = self._data['horizon_num'] * self._data['vertical_num'] * self._data["radio_num"]

    def __getitem__(self, key):
        return self._data[key]

    def __setitem__(self, key, value):
        self._data[key] = value


cfg = Config()
