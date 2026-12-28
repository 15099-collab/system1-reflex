"""冒烟测试：合成数据跑通 数据集 -> 模型 -> 损失 -> checkpoint。

运行：python -m unittest discover -s tests -v
只需要 numpy + torch，不需要屏幕和键鼠。
"""
import os
import sys
import tempfile
import unittest

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import config
from checkpoint import load_checkpoint, save_checkpoint
from dataset import RecordDataset, split_files
from goal import parse_goal_arg
from model import FastPolicy


def make_session(path: str, n: int = 40, seed: int = 0) -> None:
    rng = np.random.default_rng(seed)
    np.savez_compressed(
        path,
        frames=rng.integers(0, 255, (n, config.FRAME_H, config.FRAME_W, 3),
                            dtype=np.uint8),
        dx=rng.uniform(-0.5, 0.5, n).astype(np.float32),
        dy=rng.uniform(-0.5, 0.5, n).astype(np.float32),
        keys=(rng.random((n, len(config.KEYS))) < 0.1).astype(np.uint8),
        mouse_pos=rng.random((n, 2)).astype(np.float32),
        goal=np.zeros((n, config.GOAL_DIM), dtype=np.float32),
    )


class TestSmoke(unittest.TestCase):
    def test_model_shapes(self):
        model = FastPolicy(width=2.0).eval()
        x = torch.randn(2, config.STACK * 3, config.FRAME_H, config.FRAME_W)
        aux = torch.randn(2, config.AUX_DIM)
        with torch.no_grad():
            cont, logits = model(x, aux)
        self.assertEqual(tuple(cont.shape), (2, 2))
        self.assertEqual(tuple(logits.shape), (2, len(config.KEYS)))
        self.assertTrue(bool((cont.abs() <= 1).all()))

    def test_dataset_and_training_step(self):
        with tempfile.TemporaryDirectory() as tmp:
            files = []
            for i in range(3):
                p = os.path.join(tmp, f"session_{i}_0.npz")
                make_session(p, seed=i)
                files.append(p)
            train_files, val_files = split_files(files)
            self.assertTrue(set(train_files).isdisjoint(val_files))

            ds = RecordDataset(train_files)
            x, aux, cont, keys = ds[0]
            self.assertEqual(tuple(x.shape),
                             (config.STACK * 3, config.FRAME_H, config.FRAME_W))
            self.assertEqual(tuple(aux.shape), (config.AUX_DIM,))

            model = FastPolicy()
            opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
            batch = [torch.stack([ds[i][j] for i in range(4)]) for j in range(4)]
            bx, baux, bcont, bkeys = batch
            pred_cont, pred_logits = model(bx, baux)
            loss = (config.MOUSE_LOSS_WEIGHT
                    * nn.functional.smooth_l1_loss(pred_cont, bcont, beta=0.1)
                    + nn.functional.binary_cross_entropy_with_logits(
                        pred_logits, bkeys, pos_weight=ds.key_pos_weight()))
            loss.backward()
            opt.step()
            self.assertTrue(np.isfinite(loss.item()))

    def test_checkpoint_roundtrip_and_width(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "best.pt")
            save_checkpoint(path, FastPolicy(width=2.0), epoch=3, val_loss=0.42)
            model, meta = load_checkpoint(path, "cpu")
            self.assertEqual(model.width, 2.0)
            self.assertEqual(meta["epoch"], 3)

    def test_goal_parse(self):
        goal = parse_goal_arg("1,0,0.5")
        self.assertEqual(len(goal), config.GOAL_DIM)
        self.assertEqual(float(goal[0]), 1.0)
        self.assertEqual(float(goal[2]), 0.5)


if __name__ == "__main__":
    unittest.main()
