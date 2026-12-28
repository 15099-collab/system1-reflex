"""数据采集：录下「你的真人操作」，作为行为克隆的训练数据。

时序对齐（关键）：每个样本 = t 时刻的画面 + 光标位置，
标签 = t 到 t+1 之间你实际做的动作（鼠标总位移、期间按过的键）。
这样推理时「看到画面 -> 做动作」的因果方向和训练一致。

用法：
  python record.py                 # 3 秒倒计时后开始，F8 或 Ctrl+C 停止
  python record.py --duration 600  # 录 10 分钟自动停
  python record.py --goal 1,0,0,0,0,0,0,0   # 给这批数据打目标标签

隐私：这是全局键鼠监听 + 全屏录制，录制期间打的密码、聊天内容
都会进数据。录之前关掉无关窗口，数据不要外传。
"""
from __future__ import annotations

import argparse
import json
import os
import queue
import threading
import time

import numpy as np
from pynput import keyboard, mouse

import config
from capture import ScreenCapture
from goal import GoalReader, parse_goal_arg

_lock = threading.Lock()
_state = {"dx": 0.0, "dy": 0.0, "pressed": set(), "interval_keys": set()}
_last_pos = {"x": None, "y": None}
_stop = threading.Event()


def _key_name(k) -> str | None:
    if hasattr(k, "char") and k.char is not None:
        return k.char.lower()
    special = {
        keyboard.Key.space: "space",
        keyboard.Key.shift: "shift",
        keyboard.Key.shift_r: "shift",
        keyboard.Key.ctrl: "ctrl",
        keyboard.Key.ctrl_r: "ctrl",
        keyboard.Key.alt: "alt",
        keyboard.Key.tab: "tab",
        keyboard.Key.esc: "esc",
        keyboard.Key.enter: "enter",
    }
    return special.get(k)


def _on_move(x, y):
    with _lock:
        if _last_pos["x"] is not None:
            _state["dx"] += x - _last_pos["x"]
            _state["dy"] += y - _last_pos["y"]
        _last_pos["x"], _last_pos["y"] = x, y


def _on_press(k):
    if k == keyboard.Key.f8:
        _stop.set()
        return
    name = _key_name(k)
    if name:
        with _lock:
            _state["pressed"].add(name)
            _state["interval_keys"].add(name)


def _on_release(k):
    name = _key_name(k)
    if name:
        with _lock:
            _state["pressed"].discard(name)


def _on_click(x, y, button, pressed):
    if button == mouse.Button.left:
        name = "left_mouse"
    elif button == mouse.Button.right:
        name = "right_mouse"
    else:
        return  # 中键等不建模，直接忽略，不要误记成右键
    with _lock:
        if pressed:
            _state["pressed"].add(name)
            _state["interval_keys"].add(name)
        else:
            _state["pressed"].discard(name)


def _encode_keys(pressed) -> np.ndarray:
    vec = np.zeros(len(config.KEYS), dtype=np.uint8)
    for k in pressed:
        if k in config.KEYS:
            vec[config.KEYS.index(k)] = 1
    return vec


def _saver(q: queue.Queue) -> None:
    """后台落盘线程：压缩保存不阻塞采集循环，避免掉帧和时序漂移。"""
    while True:
        item = q.get()
        if item is None:
            return
        path, arrays = item
        np.savez_compressed(path, **arrays)
        print(f"已保存 {path}（{len(arrays['frames'])} 帧）")


def main() -> None:
    ap = argparse.ArgumentParser(description="采集行为克隆训练数据")
    ap.add_argument("--duration", type=float, default=0,
                    help="录制秒数，0 = 直到手动停止")
    ap.add_argument("--delay", type=float, default=3,
                    help="开始前倒计时秒数")
    ap.add_argument("--goal", default=None,
                    help='目标向量，如 "1,0,0,0,0,0,0,0"；不填则读 goal.json')
    ap.add_argument("--out-dir", default=config.DATA_DIR)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    fixed_goal = parse_goal_arg(args.goal) if args.goal else None
    goal_reader = GoalReader()

    k_listener = keyboard.Listener(on_press=_on_press, on_release=_on_release)
    m_listener = mouse.Listener(on_move=_on_move, on_click=_on_click)
    k_listener.start()
    m_listener.start()

    save_q: queue.Queue = queue.Queue(maxsize=4)
    saver = threading.Thread(target=_saver, args=(save_q,), daemon=True)
    saver.start()

    cap = ScreenCapture()
    mouse_ctl = mouse.Controller()
    region = config.SCREEN
    interval = 1.0 / config.FPS_TARGET
    session_id = int(time.time())
    batch = 0
    buf: dict[str, list] = {k: [] for k in
                            ("frames", "dx", "dy", "keys", "mouse_pos", "goal")}

    def flush():
        nonlocal batch
        if not buf["frames"]:
            return
        arrays = {
            "frames": np.stack(buf["frames"]).astype(np.uint8),
            "dx": np.asarray(buf["dx"], dtype=np.float32),
            "dy": np.asarray(buf["dy"], dtype=np.float32),
            "keys": np.stack(buf["keys"]).astype(np.uint8),
            "mouse_pos": np.asarray(buf["mouse_pos"], dtype=np.float32),
            "goal": np.asarray(buf["goal"], dtype=np.float32),
            "meta": np.asarray(json.dumps(config.snapshot())),
        }
        path = os.path.join(args.out_dir, f"session_{session_id}_{batch}.npz")
        save_q.put((path, arrays))
        batch += 1
        for v in buf.values():
            v.clear()

    print(f"{args.delay:.0f} 秒后开始采集，切到目标窗口。{config.STOP_KEY.upper()} 停止。")
    time.sleep(args.delay)
    print("开始采集。")
    started = time.monotonic()
    next_tick = started
    total = 0
    try:
        while not _stop.is_set():
            if args.duration and time.monotonic() - started >= args.duration:
                break
            frame = cap.grab()
            px, py = mouse_ctl.position
            pos = [(px - region["left"]) / region["width"],
                   (py - region["top"]) / region["height"]]
            goal = fixed_goal if fixed_goal is not None else goal_reader.read()

            # 从现在起累计动作，直到下一帧时刻，作为本帧的标签
            with _lock:
                _state["dx"] = 0.0
                _state["dy"] = 0.0
                _state["interval_keys"] = set(_state["pressed"])

            next_tick += interval
            wait = next_tick - time.monotonic()
            if wait > 0:
                time.sleep(wait)
            else:
                next_tick = time.monotonic()  # 落后了就重置节拍，不追赶

            with _lock:
                dx, dy = _state["dx"], _state["dy"]
                pressed = list(_state["interval_keys"])

            buf["frames"].append(frame)
            buf["dx"].append(float(np.clip(dx / config.MOUSE_NORM_PX, -1, 1)))
            buf["dy"].append(float(np.clip(dy / config.MOUSE_NORM_PX, -1, 1)))
            buf["keys"].append(_encode_keys(pressed))
            buf["mouse_pos"].append(pos)
            buf["goal"].append(goal.copy())
            total += 1
            if len(buf["frames"]) >= 600:
                flush()
    except KeyboardInterrupt:
        pass
    finally:
        flush()
        save_q.put(None)
        saver.join(timeout=30)
        cap.close()
        k_listener.stop()
        m_listener.stop()
        elapsed = time.monotonic() - started
        print(f"完成：{total} 帧，{elapsed:.0f} 秒，"
              f"实际 {total / max(elapsed, 1e-9):.1f} FPS，数据在 {args.out_dir}")


if __name__ == "__main__":
    main()
