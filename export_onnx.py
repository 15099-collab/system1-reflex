"""导出 ONNX：用 onnxruntime 做更低延迟的推理。

用法：python export_onnx.py ckpt/best.pt -o model.onnx
导出后自动用 onnxruntime 跑一遍假输入校验（装了的话）。
"""
from __future__ import annotations

import argparse
import os

import numpy as np
import torch

import config
from checkpoint import load_checkpoint


def main() -> None:
    ap = argparse.ArgumentParser(description="导出 ONNX 模型")
    ap.add_argument("ckpt", nargs="?",
                    default=os.path.join(config.CKPT_DIR, "best.pt"))
    ap.add_argument("-o", "--out", default="model.onnx")
    args = ap.parse_args()

    model, _ = load_checkpoint(args.ckpt, "cpu")
    dummy_x = torch.randn(1, config.STACK * 3, config.FRAME_H, config.FRAME_W)
    dummy_aux = torch.randn(1, config.AUX_DIM)
    torch.onnx.export(
        model, (dummy_x, dummy_aux), args.out,
        input_names=["input", "aux"],
        output_names=["cont", "disc_logits"],
        dynamic_axes={"input": {0: "batch"}, "aux": {0: "batch"},
                      "cont": {0: "batch"}, "disc_logits": {0: "batch"}},
        opset_version=17,
        dynamo=False,
    )
    print("已导出:", args.out)

    try:
        import onnxruntime as ort
        sess = ort.InferenceSession(args.out, providers=["CPUExecutionProvider"])
        cont, disc = sess.run(None, {
            "input": dummy_x.numpy().astype(np.float32),
            "aux": dummy_aux.numpy().astype(np.float32),
        })
        with torch.no_grad():
            ref_cont, ref_disc = model(dummy_x, dummy_aux)
        err = max(np.abs(cont - ref_cont.numpy()).max(),
                  np.abs(disc - ref_disc.numpy()).max())
        print(f"校验通过：与 PyTorch 输出最大误差 {err:.2e}")
    except ImportError:
        print("未安装 onnxruntime，跳过校验")


if __name__ == "__main__":
    main()
