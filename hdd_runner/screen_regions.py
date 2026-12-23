"""区分游戏帧、悬浮窗和游戏自身的按键。识别与调试绘图只单向传递数据。"""

from __future__ import annotations

import logging
import cv2
import numpy as np

_LOG = logging.getLogger(__name__)


def overlay_rects(img):
    """一条龙归一化 RGB 坐标。图例三个色块的相对位置比标题的字体稳定。"""
    boxes = []
    r, g, b = cv2.split(img[398:494, 1490:1920])
    teal = (g > 138) & (r < 161) & (b > 114) & (b < 241) & (g.astype("i") - r > 47)
    red = (r > 180) & (g < 186) & (b < 158) & (r.astype("i") - g > 40)
    yellow = (r > 175) & (g > 149) & (b < 165) & (g.astype("i") - b > 45)

    def mask(v, n):
        return cv2.dilate(v.astype("uint8"), np.ones((9, n), np.uint8))

    ys, xs = np.nonzero(
        teal[:, :165]
        & (mask(red, 13)[:, 70:235] > 0)
        & (mask(yellow, 23)[:, 232:397] > 0)
    )
    if len(xs) >= 5:
        u = int(np.median(xs)) + 1490 - 17
        v = int(np.median(ys)) + 398 - 319
        # 允许有缩放和窗口边框造成的小量误差
        boxes.append((u - 5, v - 5, min(u + 356, 1920), v + 342))
    # 日志标题横条 + 下方深色背景。日志关闭时不丢掉左下角的场景。
    log = img[710:868:2, :650:2]
    r, g, b = cv2.split(log)
    stripe = (r > 190) & (g > 143) & (b < 100)
    ys = np.flatnonzero(stripe[:, :247].mean(1) > 0.62)
    if ys.size >= 5:
        y = 710 + int(ys[0]) * 2
        if np.mean(img[y + 47 : y + 134 : 4, 8:486:4, :].max(2) < 92) > 0.53:
            xs = np.flatnonzero(stripe[ys].mean(0) > 0.32)
            boxes.append((0, y - 4, min(650, max(525, int(xs[-1]) * 2 + 6)), 1080))
    return tuple(boxes)


def hud_mask(img):
    """在 320×180 图上仅剔除已找到的前景。右下角按钮之间的路面仍可采样。"""
    invalid = np.zeros((180, 320), np.uint8)
    for x, y, u, v in overlay_rects(img):
        invalid[y // 6 : (v + 5) // 6, x // 6 : (u + 5) // 6] = 1
    # 从四个圆的共同偏移定位按键，允许分辨率缩放或拍屏透视带来少量偏移。
    patch = cv2.resize(img[852:, 1332:], (196, 76), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(patch, cv2.COLOR_RGB2GRAY)
    circles = cv2.HoughCircles(
        gray,
        cv2.HOUGH_GRADIENT,
        dp=1,
        minDist=26,
        param1=62,
        param2=15,
        minRadius=10,
        maxRadius=16,
    )
    centers = (484, 521, 557, 592)
    offsets = []
    if circles is not None:
        for x, y, _ in circles.reshape(-1, 3):
            x, y = x + 444, y + 284
            u = min(centers, key=lambda c: abs(x - c))
            if abs(x - u) <= 12 and abs(y - 322) <= 10:
                offsets.append((x - u, y - 322))
    if len(offsets) >= 3:
        dx, dy = np.median(offsets, axis=0)
        for cx, cy in [(x, 322) for x in centers] + [(592, 276)]:
            x, y = round((cx + dx) / 2), round((cy + dy) / 2)
            cv2.circle(invalid, (x, y), 8, 1, -1)
            cv2.rectangle(invalid, (x - 4, y + 8), (x + 4, y + 14), 1, -1)
    return invalid.astype(bool)


class GameView:
    """桌面采集包含悬浮窗时尝试单独截取游戏窗口，失败时只遮去实际检出的面板。"""

    def __init__(self):
        self.retry = -1.0
        self.warned = False

    def read(self, controller, img, stamp):
        if img is None or img.shape != (1080, 1920, 3):
            return img, stamp
        boxes = overlay_rects(img)
        if not boxes:
            return img, stamp
        if stamp is not None and stamp >= self.retry:
            try:
                at, other = controller.screenshot(independent=True)
                if (
                    isinstance(other, np.ndarray)
                    and other.shape == img.shape
                    and at is not None
                    and at >= stamp
                    and other.dtype == img.dtype
                    and not overlay_rects(other)
                    and other[::20, ::20].std() > 6
                    and cv2.absdiff(
                        img[90:720:16, 180:1480:16], other[90:720:16, 180:1480:16]
                    ).mean()
                    < 48
                ):
                    return other, at
            except (
                TypeError,
                ValueError,
                AttributeError,
                RuntimeError,
                OSError,
                cv2.error,
            ):
                if not self.warned:
                    _LOG.debug("[HDD] 宿主未提供有效的独立窗口帧", exc_info=True)
            self.retry = stamp + 2.0
        if not self.warned:
            _LOG.info("[HDD] 无独立游戏窗口帧，暂时排除已检测到的浮窗")
            self.warned = True
        out = img.copy()
        for x, y, u, v in boxes:
            out[y:v, x:u] = 0
        return out, stamp
