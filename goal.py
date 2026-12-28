"""慢系统 -> 快系统的目标向量接口。

慢系统（大模型规划器，低频运行）把当前目标写进 goal.json，
快系统每个 tick 读一次（文件没变就不重复解析），拼进网络辅助输入。

goal.json 格式（二选一）：
    {"goal": [1, 0, 0, 0, 0, 0, 0, 0]}
    [1, 0, 0, 0, 0, 0, 0, 0]

每一维的含义由使用者约定。文件不存在或格式不对时返回全零向量，
快系统退化为纯模仿模式，不会崩。
"""
from __future__ import annotations

import json
import os

import numpy as np

import config


class GoalReader:
    def __init__(self, path: str | None = None, dim: int | None = None):
        self.path = path or config.GOAL_FILE
        self.dim = dim or config.GOAL_DIM
        self._mtime: float | None = None
        self._goal = np.zeros(self.dim, dtype=np.float32)

    def read(self) -> np.ndarray:
        try:
            mtime = os.path.getmtime(self.path)
        except OSError:
            return self._goal
        if mtime == self._mtime:
            return self._goal
        self._mtime = mtime
        try:
            with open(self.path, encoding="utf-8") as f:
                data = json.load(f)
            vec = data["goal"] if isinstance(data, dict) else data
            arr = np.asarray(vec, dtype=np.float32).reshape(-1)
            goal = np.zeros(self.dim, dtype=np.float32)
            n = min(self.dim, len(arr))
            goal[:n] = np.clip(arr[:n], -1.0, 1.0)
            self._goal = goal
        except Exception:
            pass  # 慢系统写到一半/格式错误：沿用上一个目标
        return self._goal


def parse_goal_arg(text: str | None, dim: int | None = None) -> np.ndarray:
    """解析命令行 --goal "1,0,0,..." 形式的目标向量。"""
    dim = dim or config.GOAL_DIM
    goal = np.zeros(dim, dtype=np.float32)
    if not text:
        return goal
    values = [float(v) for v in text.split(",") if v.strip()]
    n = min(dim, len(values))
    goal[:n] = np.clip(values[:n], -1.0, 1.0)
    return goal
