"""离线评估：在录制数据上回放模型预测，先看指标再决定要不要真跑。

用法：python evaluate.py [ckpt/best.pt] [--data-dir data]
输出：鼠标位移平均误差（像素/帧）、每个按键的精确率/召回率/F1。
"""
from __future__ import annotations

import argparse
import os

import numpy as np
import torch
from torch.utils.data import DataLoader

import config
from checkpoint import load_checkpoint
from dataset import RecordDataset


def main() -> None:
    ap = argparse.ArgumentParser(description="离线评估快系统模型")
    ap.add_argument("ckpt", nargs="?",
                    default=os.path.join(config.CKPT_DIR, "best.pt"))
    ap.add_argument("--data-dir", default=config.DATA_DIR)
    ap.add_argument("--key-threshold", type=float, default=0.5)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, _ = load_checkpoint(args.ckpt, device)
    ds = RecordDataset(data_dir=args.data_dir)
    dl = DataLoader(ds, batch_size=64, shuffle=False, num_workers=0)

    cont_err, probs_all, keys_all = [], [], []
    with torch.no_grad():
        for x, aux, cont, keys in dl:
            pred_cont, pred_logits = model(x.to(device), aux.to(device))
            cont_err.append((pred_cont.cpu() - cont).abs().numpy())
            probs_all.append(torch.sigmoid(pred_logits).cpu().numpy())
            keys_all.append(keys.numpy())
    cont_err = np.concatenate(cont_err) * config.MOUSE_NORM_PX
    probs = np.concatenate(probs_all)
    keys = np.concatenate(keys_all)
    pred_keys = (probs > args.key_threshold).astype(np.uint8)

    print(f"样本 {len(ds)}")
    print(f"鼠标位移平均误差: dx {cont_err[:, 0].mean():.1f}px  "
          f"dy {cont_err[:, 1].mean():.1f}px（每帧）")
    print(f"{'按键':<14}{'出现率':>8}{'精确率':>8}{'召回率':>8}{'F1':>8}")
    f1s = []
    for i, name in enumerate(config.KEYS):
        tp = int(((pred_keys[:, i] == 1) & (keys[:, i] == 1)).sum())
        fp = int(((pred_keys[:, i] == 1) & (keys[:, i] == 0)).sum())
        fn = int(((pred_keys[:, i] == 0) & (keys[:, i] == 1)).sum())
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) \
            if precision + recall else 0.0
        if keys[:, i].sum() > 0:
            f1s.append(f1)
        print(f"{name:<14}{keys[:, i].mean():>8.1%}{precision:>8.2f}"
              f"{recall:>8.2f}{f1:>8.2f}")
    if f1s:
        print(f"按键宏平均 F1（只算出现过的键）: {np.mean(f1s):.3f}")
    print("提醒：离线指标好不等于闭环能跑，行为克隆会误差累积，"
          "真跑前先 infer.py --dry-run。")


if __name__ == "__main__":
    main()
