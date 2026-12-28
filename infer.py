"""快系统本体：实时闭环推理。

用法：
  python infer.py --dry-run        # 演练：只打印预测，不动键鼠（先跑这个）
  python infer.py                  # 真跑：3 秒倒计时后接管键鼠
  python infer.py model.onnx --onnx

安全：F8 停止，F9 暂停/恢复；config.TARGET_WINDOW_TITLE 非空时，
目标窗口不在前台就自动暂停并松开所有键。
"""
from __future__ import annotations

import argparse
import collections
import os
import threading
import time

import numpy as np
import torch
from pynput import keyboard

import config
from act import apply_action, foreground_window_title, mouse_position, release_all
from capture import ScreenCapture
from checkpoint import load_checkpoint
from goal import GoalReader

try:
    import onnxruntime as ort
    _HAS_ORT = True
except Exception:
    _HAS_ORT = False

_stop = threading.Event()
_paused = threading.Event()


def _hotkey_listener() -> keyboard.Listener:
    def on_press(k):
        if k == keyboard.Key.f8:
            _stop.set()
        elif k == keyboard.Key.f9:
            if _paused.is_set():
                _paused.clear()
                print("\n已恢复")
            else:
                _paused.set()
                release_all()
                print("\n已暂停（F9 恢复，F8 停止）")
    listener = keyboard.Listener(on_press=on_press)
    listener.start()
    return listener


def main() -> None:
    ap = argparse.ArgumentParser(description="快系统实时推理")
    ap.add_argument("ckpt", nargs="?",
                    default=os.path.join(config.CKPT_DIR, "best.pt"))
    ap.add_argument("--onnx", action="store_true", help="用 ONNX Runtime 推理")
    ap.add_argument("--dry-run", action="store_true",
                    help="只打印预测动作，不实际控制键鼠")
    ap.add_argument("--no-smooth", action="store_true", help="关闭鼠标平滑")
    ap.add_argument("--delay", type=float, default=3, help="启动倒计时秒数")
    ap.add_argument("--key-threshold", type=float, default=0.5,
                    help="按键概率阈值")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if args.onnx:
        if not _HAS_ORT:
            raise SystemExit("未安装 onnxruntime，请先 pip install onnxruntime"
                             "（GPU 版用 onnxruntime-gpu）")
        if not os.path.exists(args.ckpt):
            raise SystemExit(f"ONNX 模型不存在: {args.ckpt}")
        providers = [p for p in ("CUDAExecutionProvider", "CPUExecutionProvider")
                     if p in ort.get_available_providers()]
        sess = ort.InferenceSession(args.ckpt, providers=providers)
        model = None
    else:
        model, meta = load_checkpoint(args.ckpt, device)
        sess = None
        if meta:
            print(f"checkpoint: epoch={meta.get('epoch')} "
                  f"val_loss={meta.get('val_loss')}")

    cap = ScreenCapture()
    goal_reader = GoalReader()
    listener = _hotkey_listener()
    stack = collections.deque(
        [np.zeros((config.FRAME_H, config.FRAME_W, 3), dtype=np.uint8)
         for _ in range(config.STACK)], maxlen=config.STACK)
    sm_x = sm_y = 0.0
    latency_ema = 0.0
    region = config.SCREEN
    interval = 1.0 / config.FPS_TARGET

    mode = "演练（不动键鼠）" if args.dry_run else "真跑（接管键鼠）"
    print(f"快系统启动 [{mode}] device={device} onnx={bool(sess)}")
    print(f"{args.delay:.0f} 秒后开始，切到目标窗口。F8 停止，F9 暂停。")
    time.sleep(args.delay)

    next_tick = time.monotonic()
    last_print = 0.0
    try:
        while not _stop.is_set():
            t0 = time.perf_counter()
            if _paused.is_set():
                time.sleep(0.05)
                next_tick = time.monotonic()
                continue
            if config.TARGET_WINDOW_TITLE and \
                    config.TARGET_WINDOW_TITLE not in foreground_window_title():
                release_all()
                time.sleep(0.1)
                next_tick = time.monotonic()
                continue

            frame = cap.grab()
            stack.append(frame)
            win = np.stack(list(stack))                       # (stack,H,W,3)
            win = win.transpose(0, 3, 1, 2).reshape(
                1, config.STACK * 3, config.FRAME_H, config.FRAME_W)
            x = win.astype(np.float32) / 255.0

            px, py = mouse_position()
            aux = np.concatenate([
                [(px - region["left"]) / region["width"],
                 (py - region["top"]) / region["height"]],
                goal_reader.read(),
            ]).astype(np.float32).reshape(1, -1)

            if sess is not None:
                names = [i.name for i in sess.get_inputs()]
                cont, disc_logits = sess.run(None, {names[0]: x, names[1]: aux})
                cont, disc_logits = cont[0], disc_logits[0]
            else:
                with torch.no_grad():
                    cont_t, disc_t = model(
                        torch.from_numpy(x).to(device),
                        torch.from_numpy(aux).to(device))
                    cont = cont_t[0].cpu().numpy()
                    disc_logits = disc_t[0].cpu().numpy()

            dx_px = float(cont[0]) * config.MOUSE_NORM_PX * config.MOUSE_SCALE_X
            dy_px = float(cont[1]) * config.MOUSE_NORM_PX * config.MOUSE_SCALE_Y
            if args.no_smooth:
                sm_x, sm_y = dx_px, dy_px
            else:
                s = config.MOUSE_SMOOTH
                sm_x = s * sm_x + (1 - s) * dx_px
                sm_y = s * sm_y + (1 - s) * dy_px

            probs = 1.0 / (1.0 + np.exp(-disc_logits))
            active = [config.KEYS[i] for i, p in enumerate(probs)
                      if p > args.key_threshold]

            if not args.dry_run:
                apply_action(sm_x, sm_y, active)

            dt = time.perf_counter() - t0
            latency_ema = dt if latency_ema == 0 else 0.9 * latency_ema + 0.1 * dt
            now = time.monotonic()
            if now - last_print >= 1.0:
                last_print = now
                print(f"\r延迟 {latency_ema * 1000:5.1f}ms  "
                      f"dx={sm_x:6.1f} dy={sm_y:6.1f}  键={active[:6]}",
                      end="", flush=True)

            next_tick += interval
            wait = next_tick - time.monotonic()
            if wait > 0:
                time.sleep(wait)
            else:
                next_tick = time.monotonic()
    except KeyboardInterrupt:
        pass
    finally:
        release_all()
        cap.close()
        listener.stop()
        print("\n快系统已停止，按键已释放")


if __name__ == "__main__":
    main()
