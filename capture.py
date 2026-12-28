"""屏幕采集：mss 直接抓原始像素转 numpy，避免 PIL 开销。

Windows 上先开启 DPI 感知，否则显示缩放不是 100% 时，抓屏坐标和
鼠标坐标会对不上（一个是逻辑像素、一个是物理像素）。
"""
from __future__ import annotations

import numpy as np
import mss
import cv2

import config


def _enable_dpi_awareness() -> None:
    try:
        import ctypes
        # PROCESS_PER_MONITOR_DPI_AWARE = 2
        ctypes.windll.shcore.SetProcessDpiAwareness(2)
    except Exception:
        pass  # 非 Windows 或已设置过


class ScreenCapture:
    """高性能屏幕采集器。grab() -> (FRAME_H, FRAME_W, 3) uint8 BGR。"""

    def __init__(self, region: dict | None = None):
        _enable_dpi_awareness()
        self.region = dict(region or config.SCREEN)
        for key in ("top", "left", "width", "height"):
            if key not in self.region or int(self.region[key]) <= 0 and key in ("width", "height"):
                raise ValueError(f"采集区域不合法: {self.region}")
        self._sct = mss.MSS()

    def grab_raw(self) -> np.ndarray:
        """抓一帧原始画面 -> BGR (H, W, 3) uint8（副本，可安全持有）。"""
        shot = self._sct.grab(self.region)
        # np.asarray(shot) 是 BGRA 视图，copy 后丢 alpha，避免引用底层缓冲
        return np.asarray(shot, dtype=np.uint8)[:, :, :3].copy()

    def grab(self) -> np.ndarray:
        """抓一帧并缩放到网络输入尺寸 (FRAME_H, FRAME_W, 3) BGR。"""
        img = self.grab_raw()
        if img.shape[1] != config.FRAME_W or img.shape[0] != config.FRAME_H:
            img = cv2.resize(img, (config.FRAME_W, config.FRAME_H),
                             interpolation=cv2.INTER_AREA)
        return img

    def close(self) -> None:
        self._sct.close()

    def __enter__(self) -> "ScreenCapture":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


if __name__ == "__main__":
    import time
    with ScreenCapture() as cap:
        cap.grab()  # 预热
        n = 120
        t0 = time.perf_counter()
        for _ in range(n):
            cap.grab()
        dt = (time.perf_counter() - t0) / n
    print(f"平均每帧 {dt*1000:.1f} ms，约 {1/dt:.1f} FPS")
    print("目标帧率", config.FPS_TARGET, "FPS；抓屏达不到目标时先缩小 SCREEN 区域")
