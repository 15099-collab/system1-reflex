"""Checkpoint 保存/加载。

新格式是一个 dict：{"state_dict": ..., "config": 配置快照, "epoch": ...,
"val_loss": ...}。加载时校验配置快照与当前 config.py 是否兼容，
不兼容直接报错说明哪项对不上，而不是静默跑出乱动作。
也兼容旧格式（裸 state_dict），但会提示无法校验。
"""
from __future__ import annotations

import os

import torch

import config
from model import FastPolicy


def save_checkpoint(path: str, model: FastPolicy, epoch: int,
                    val_loss: float) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    torch.save(
        {
            "state_dict": model.state_dict(),
            "config": config.snapshot(),
            "epoch": epoch,
            "val_loss": val_loss,
            "model_width": getattr(model, "width", config.MODEL_WIDTH),
        },
        path,
    )


def load_checkpoint(path: str, device: str = "cpu") -> tuple[FastPolicy, dict]:
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"checkpoint 不存在: {path}（先运行 record.py 采集、train.py 训练）")
    obj = torch.load(path, map_location=device, weights_only=True)
    meta: dict = {}
    if isinstance(obj, dict) and "state_dict" in obj:
        state = obj["state_dict"]
        meta = {k: v for k, v in obj.items() if k != "state_dict"}
        saved_cfg = obj.get("config") or {}
        problems = config.check_snapshot(saved_cfg)
        if problems:
            raise ValueError(
                "checkpoint 与当前 config.py 不兼容，请改回录制/训练时的配置"
                "或重新训练：\n  " + "\n  ".join(problems))
    else:
        state = obj
        print("警告: 旧格式 checkpoint（无配置快照），无法校验兼容性")
    model = FastPolicy(width=meta.get("model_width")).to(device)
    model.load_state_dict(state)
    model.eval()
    return model, meta
