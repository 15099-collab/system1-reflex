"""策略网络（快系统本体）：像素 + 辅助输入 -> 动作。

输入：
  - x:   帧堆叠 (B, STACK*3, H, W)，float32，[0,1]
  - aux: (B, AUX_DIM) = 光标位置 (x, y) + 慢系统目标向量
输出：
  - cont:        (B, 2) tanh，归一化鼠标位移，1.0 = MOUSE_NORM_PX 像素
  - disc_logits: (B, K) 未过 sigmoid 的按键 logits（训练用
                 BCEWithLogitsLoss，推理时自己 sigmoid）

纯 CNN + 小 MLP，无 RNN，为低延迟设计。空间池化保留 4x4 特征图而不是
压成 1x1，否则“目标在屏幕哪个位置”这个信息会被池化抹掉。
"""
from __future__ import annotations

import torch
import torch.nn as nn

import config


class FastPolicy(nn.Module):
    def __init__(self, in_channels: int | None = None,
                 num_keys: int | None = None,
                 aux_dim: int | None = None,
                 width: float | None = None):
        super().__init__()
        in_channels = in_channels or config.STACK * 3
        num_keys = num_keys or len(config.KEYS)
        aux_dim = aux_dim if aux_dim is not None else config.AUX_DIM
        self.aux_dim = aux_dim
        self.width = width if width is not None else config.MODEL_WIDTH

        def ch(base: int) -> int:
            return max(8, int(round(base * self.width / 8)) * 8)

        def block(cin: int, cout: int, kernel: int, stride: int) -> nn.Sequential:
            return nn.Sequential(
                nn.Conv2d(cin, cout, kernel, stride=stride,
                          padding=kernel // 2),
                nn.GroupNorm(8, cout),
                nn.SiLU(inplace=True),
            )

        self.backbone = nn.Sequential(
            block(in_channels, ch(32), 5, 2),
            block(ch(32), ch(64), 3, 2),
            block(ch(64), ch(128), 3, 2),
            block(ch(128), ch(128), 3, 1),
            nn.AdaptiveAvgPool2d((4, 4)),
        )
        self.aux_mlp = nn.Sequential(
            nn.Linear(aux_dim, 32),
            nn.SiLU(inplace=True),
        ) if aux_dim > 0 else None

        feat_dim = ch(128) * 4 * 4 + (32 if aux_dim > 0 else 0)
        self.trunk = nn.Sequential(
            nn.Linear(feat_dim, 256),
            nn.SiLU(inplace=True),
            nn.Dropout(0.1),
        )
        self.cont_head = nn.Linear(256, 2)
        self.disc_head = nn.Linear(256, num_keys)

    def forward(self, x: torch.Tensor,
                aux: torch.Tensor | None = None):
        f = self.backbone(x).flatten(1)
        if self.aux_mlp is not None:
            if aux is None:
                aux = x.new_zeros(x.size(0), self.aux_dim)
            f = torch.cat([f, self.aux_mlp(aux)], dim=1)
        h = self.trunk(f)
        cont = torch.tanh(self.cont_head(h))
        disc_logits = self.disc_head(h)
        return cont, disc_logits


if __name__ == "__main__":
    m = FastPolicy().eval()
    x = torch.randn(2, config.STACK * 3, config.FRAME_H, config.FRAME_W)
    aux = torch.randn(2, config.AUX_DIM)
    with torch.no_grad():
        cont, disc = m(x, aux)
    print("连续头:", tuple(cont.shape), "离散头(logits):", tuple(disc.shape))
    n = sum(p.numel() for p in m.parameters())
    print(f"参数量: {n/1e6:.2f}M")
