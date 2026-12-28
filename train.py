"""行为克隆训练：让策略网络学你的操作。

运行：python train.py [--epochs 30] [--data-dir data]
产出：ckpt/best.pt（验证集最优）、ckpt/last.pt，均含配置快照。
"""
from __future__ import annotations

import argparse
import os
import random
import time

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

import config
from checkpoint import save_checkpoint
from dataset import RecordDataset, list_session_files, split_files
from model import FastPolicy


def compute_loss(model, batch, device, pos_weight):
    x, aux, cont, keys = [t.to(device, non_blocking=True) for t in batch]
    pred_cont, pred_logits = model(x, aux)
    mouse_loss = nn.functional.smooth_l1_loss(pred_cont, cont, beta=0.1)
    key_loss = nn.functional.binary_cross_entropy_with_logits(
        pred_logits, keys, pos_weight=pos_weight)
    loss = (config.MOUSE_LOSS_WEIGHT * mouse_loss
            + config.KEY_LOSS_WEIGHT * key_loss)
    return loss, mouse_loss.detach(), key_loss.detach()


def main() -> None:
    ap = argparse.ArgumentParser(description="训练快系统策略网络")
    ap.add_argument("--epochs", type=int, default=config.EPOCHS)
    ap.add_argument("--data-dir", default=config.DATA_DIR)
    ap.add_argument("--out-dir", default=config.CKPT_DIR)
    ap.add_argument("--batch-size", type=int, default=config.BATCH_SIZE)
    ap.add_argument("--lr", type=float, default=config.LR)
    ap.add_argument("--width", type=float, default=config.MODEL_WIDTH,
                    help="模型宽度倍率，云端大 GPU 可用 2.0")
    ap.add_argument("--time-budget-minutes", type=float, default=0,
                    help="限时训练：到时在当前 epoch 结束后停，best.pt 已保存。"
                         "如服务器只给 10 分钟，填 8，留 2 分钟下载结果")
    args = ap.parse_args()

    random.seed(config.SEED)
    np.random.seed(config.SEED)
    torch.manual_seed(config.SEED)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("device:", device)

    files = list_session_files(args.data_dir)
    train_files, val_files = split_files(files)
    if len(files) <= 1:
        # 单个会话：按时间切，前 90% 训练、后 10% 验证
        train_ds = RecordDataset(train_files, index_range=(0.0, 1 - config.VAL_SPLIT))
        val_ds = RecordDataset(val_files, index_range=(1 - config.VAL_SPLIT, 1.0))
    else:
        train_ds = RecordDataset(train_files)
        val_ds = RecordDataset(val_files)
    print(f"训练样本 {len(train_ds)}，验证样本 {len(val_ds)}")

    train_dl = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                          num_workers=0, drop_last=len(train_ds) > args.batch_size)
    val_dl = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                        num_workers=0)

    model = FastPolicy(width=args.width).to(device)
    print(f"模型宽度 {args.width}，参数量 "
          f"{sum(p.numel() for p in model.parameters()) / 1e6:.2f}M")
    pos_weight = train_ds.key_pos_weight().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=device == "cuda")

    os.makedirs(args.out_dir, exist_ok=True)
    best_val = float("inf")
    train_started = time.monotonic()
    for ep in range(args.epochs):
        model.train()
        tot = 0.0
        for batch in train_dl:
            with torch.amp.autocast("cuda", enabled=device == "cuda"):
                loss, _, _ = compute_loss(model, batch, device, pos_weight)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            tot += loss.item() * batch[0].size(0)
        sched.step()

        model.eval()
        vloss = vmouse = vkey = 0.0
        with torch.no_grad():
            for batch in val_dl:
                loss, ml, kl = compute_loss(model, batch, device, pos_weight)
                n = batch[0].size(0)
                vloss += loss.item() * n
                vmouse += ml.item() * n
                vkey += kl.item() * n
        vloss /= len(val_ds)
        print(f"epoch {ep + 1}/{args.epochs}  "
              f"train={tot / len(train_ds):.4f}  val={vloss:.4f}  "
              f"(mouse={vmouse / len(val_ds):.4f} key={vkey / len(val_ds):.4f})")

        save_checkpoint(os.path.join(args.out_dir, "last.pt"), model, ep + 1, vloss)
        if vloss < best_val:
            best_val = vloss
            save_checkpoint(os.path.join(args.out_dir, "best.pt"), model, ep + 1, vloss)
            print("  -> 保存 best.pt")

        elapsed_min = (time.monotonic() - train_started) / 60
        if args.time_budget_minutes and elapsed_min >= args.time_budget_minutes:
            print(f"已用 {elapsed_min:.1f} 分钟，达到时间预算，停止训练"
                  f"（共 {ep + 1} 个 epoch，best.pt 已保存）")
            break

    print(f"训练完成。best val_loss={best_val:.4f}，模型在 {args.out_dir}/best.pt")
    print("先跑 evaluate.py 看离线指标，再用 infer.py --dry-run 演练，最后才真跑。")


if __name__ == "__main__":
    main()
