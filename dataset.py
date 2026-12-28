"""数据集：加载采集的 npz 会话，构造「帧堆叠 + 辅助输入 -> 动作」样本。

内存策略：帧以 uint8 原样留在内存里，__getitem__ 时才拼堆叠、转
float。旧写法把全部样本预展开成 float32，20 分钟数据要 65GB，
这里同等数据约 2GB（uint8 帧本身）。

npz 字段（record.py 写入）：
  frames    (N, H, W, 3) uint8
  dx, dy    (N,) float32，已按 MOUSE_NORM_PX 归一化并截断到 [-1, 1]
  keys      (N, K) uint8
  mouse_pos (N, 2) float32，光标在采集区域内的归一化坐标 [0, 1]
  goal      (N, GOAL_DIM) float32，慢系统目标向量
旧数据没有 mouse_pos/goal 时自动补零，仍可训练（效果打折）。
"""
from __future__ import annotations

import glob
import os
import random

import numpy as np
import torch
from torch.utils.data import Dataset

import config


def list_session_files(data_dir: str | None = None) -> list[str]:
    data_dir = data_dir or config.DATA_DIR
    return sorted(glob.glob(os.path.join(data_dir, "session_*.npz")))


def split_files(files: list[str], val_split: float = config.VAL_SPLIT,
                seed: int = config.SEED) -> tuple[list[str], list[str]]:
    """按会话文件划分训练/验证集。

    不能随机抽帧划分：相邻帧几乎一样，验证分数会虚高。
    只有一个文件时返回 ([f], [f])，调用方用 index_range 按时间切。
    """
    if len(files) <= 1:
        return files, files
    shuffled = list(files)
    random.Random(seed).shuffle(shuffled)
    n_val = max(1, int(round(len(files) * val_split)))
    n_val = min(n_val, len(files) - 1)
    return shuffled[n_val:], shuffled[:n_val]


class RecordDataset(Dataset):
    """合并多个 session_*.npz 的样本。

    index_range: (start_frac, end_frac)，只取每个会话该时间段的样本，
    单文件时用它按时间切训练/验证，避免相邻帧泄漏。
    """

    def __init__(self, files: list[str] | None = None,
                 data_dir: str | None = None,
                 stack: int | None = None,
                 index_range: tuple[float, float] = (0.0, 1.0)):
        self.stack = stack or config.STACK
        files = files if files is not None else list_session_files(data_dir)
        if not files:
            raise FileNotFoundError(
                f"{data_dir or config.DATA_DIR} 下没有 session_*.npz，"
                "请先运行 record.py 采集数据")

        self.sessions: list[dict] = []
        self.index: list[tuple[int, int]] = []  # (session 下标, 帧下标 t)
        for path in files:
            with np.load(path) as d:
                frames = d["frames"]
                n = len(frames)
                session = {
                    "frames": frames,
                    "dx": d["dx"].astype(np.float32),
                    "dy": d["dy"].astype(np.float32),
                    "keys": d["keys"].astype(np.uint8),
                    "mouse_pos": (d["mouse_pos"].astype(np.float32)
                                  if "mouse_pos" in d
                                  else np.zeros((n, 2), dtype=np.float32)),
                    "goal": (d["goal"].astype(np.float32)
                             if "goal" in d
                             else np.zeros((n, config.GOAL_DIM),
                                           dtype=np.float32)),
                }
            if session["frames"].shape[1:3] != (config.FRAME_H, config.FRAME_W):
                raise ValueError(
                    f"{path} 帧尺寸 {session['frames'].shape[1:3]} 与配置 "
                    f"({config.FRAME_H}, {config.FRAME_W}) 不一致，"
                    "请改回录制时的 FRAME_W/H 或重新录制")
            sid = len(self.sessions)
            self.sessions.append(session)
            start = max(self.stack - 1, int(n * index_range[0]))
            end = int(n * index_range[1])
            self.index.extend((sid, t) for t in range(start, end))

        if not self.index:
            raise ValueError("数据太少：样本数为 0，先多录一会儿")
        print(f"加载完成：{len(self.index)} 个样本，来自 {len(files)} 个会话文件")

    def __len__(self) -> int:
        return len(self.index)

    def __getitem__(self, i: int):
        sid, t = self.index[i]
        s = self.sessions[sid]
        win = s["frames"][t - self.stack + 1:t + 1]      # (stack,H,W,3)
        win = win.transpose(0, 3, 1, 2).reshape(
            self.stack * 3, config.FRAME_H, config.FRAME_W)
        x = torch.from_numpy(np.ascontiguousarray(win)).float() / 255.0
        aux = np.concatenate([s["mouse_pos"][t], s["goal"][t]])
        cont = torch.tensor([s["dx"][t], s["dy"][t]], dtype=torch.float32)
        keys = torch.from_numpy(s["keys"][t].astype(np.float32))
        return x, torch.from_numpy(aux.astype(np.float32)), cont, keys

    def key_pos_weight(self, max_weight: float = 50.0) -> torch.Tensor:
        """每个按键的正样本权重（负/正比），缓解技能键几乎没人按的不平衡。"""
        keys = np.concatenate(
            [s["keys"][self.stack - 1:] for s in self.sessions])
        pos = keys.sum(axis=0).astype(np.float64)
        neg = len(keys) - pos
        weight = np.where(pos > 0, neg / np.maximum(pos, 1), 1.0)
        return torch.tensor(np.clip(weight, 1.0, max_weight),
                            dtype=torch.float32)


if __name__ == "__main__":
    ds = RecordDataset()
    x, aux, cont, keys = ds[0]
    print("x", tuple(x.shape), "aux", tuple(aux.shape),
          "cont", tuple(cont.shape), "keys", tuple(keys.shape))
