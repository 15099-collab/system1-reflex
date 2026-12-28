"""键鼠控制：pynput 系统级合成事件。

只用于你自己的电脑、你有权自动化的环境（单机游戏、自己的程序、
无障碍辅助等）。带反作弊的在线游戏可能封号，本项目不提供绕过手段。

状态管理：键盘和鼠标键都只在状态变化时按下/释放，重复 press 会让
拖拽和长按失效，所以这里统一记账。
"""
from __future__ import annotations

from typing import Iterable

import config

_mouse = None
_kb = None
_pressed_kb: set[str] = set()
_pressed_mouse: set[str] = set()


def _controllers():
    global _mouse, _kb
    if _mouse is None:
        from pynput import keyboard, mouse
        _mouse = mouse.Controller()
        _kb = keyboard.Controller()
    return _mouse, _kb


def _kb_key(name: str):
    from pynput import keyboard
    special = {
        "space": keyboard.Key.space,
        "shift": keyboard.Key.shift,
        "ctrl": keyboard.Key.ctrl,
        "alt": keyboard.Key.alt,
        "tab": keyboard.Key.tab,
        "esc": keyboard.Key.esc,
        "enter": keyboard.Key.enter,
    }
    if name in special:
        return special[name]
    if len(name) == 1:
        return name
    raise ValueError(f"未知按键: {name}（在 act.py 的 special 表里补）")


def mouse_position() -> tuple[int, int]:
    mouse, _ = _controllers()
    x, y = mouse.position
    return int(x), int(y)


def move_mouse(dx: float, dy: float) -> None:
    """相对移动鼠标，单帧位移钳制在 MAX_MOUSE_STEP_PX 以内。"""
    limit = config.MAX_MOUSE_STEP_PX
    dx = max(-limit, min(limit, dx))
    dy = max(-limit, min(limit, dy))
    if dx or dy:
        mouse, _ = _controllers()
        mouse.move(int(round(dx)), int(round(dy)))


def _set_mouse_buttons(active: set[str]) -> None:
    from pynput import mouse as mouse_mod
    mouse, _ = _controllers()
    buttons = {"left_mouse": mouse_mod.Button.left,
               "right_mouse": mouse_mod.Button.right}
    for name, button in buttons.items():
        want = name in active
        have = name in _pressed_mouse
        if want and not have:
            mouse.press(button)
            _pressed_mouse.add(name)
        elif have and not want:
            mouse.release(button)
            _pressed_mouse.discard(name)


def _set_keyboard(active: set[str]) -> None:
    _, kb = _controllers()
    for name in _pressed_kb - active:
        kb.release(_kb_key(name))
    for name in active - _pressed_kb:
        kb.press(_kb_key(name))
    _pressed_kb.clear()
    _pressed_kb.update(active)


def apply_action(mouse_dx: float, mouse_dy: float, keys: Iterable[str]) -> None:
    """执行一步动作：移动鼠标 + 同步键盘状态 + 同步鼠标键状态。"""
    keys = set(keys)
    move_mouse(mouse_dx, mouse_dy)
    _set_keyboard({k for k in keys if k not in ("left_mouse", "right_mouse")})
    _set_mouse_buttons({k for k in keys if k in ("left_mouse", "right_mouse")})


def release_all() -> None:
    """释放所有按住的键，退出/暂停时调用，防止卡键。"""
    try:
        _set_keyboard(set())
        _set_mouse_buttons(set())
    except Exception:
        pass


def foreground_window_title() -> str:
    """当前前台窗口标题（仅 Windows，其它平台返回空字符串）。"""
    try:
        import ctypes
        hwnd = ctypes.windll.user32.GetForegroundWindow()
        length = ctypes.windll.user32.GetWindowTextLengthW(hwnd)
        buf = ctypes.create_unicode_buffer(length + 1)
        ctypes.windll.user32.GetWindowTextW(hwnd, buf, length + 1)
        return buf.value
    except Exception:
        return ""
