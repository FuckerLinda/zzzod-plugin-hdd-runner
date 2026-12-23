"""把寻路所用的局部通行图显示在游戏客户区右上角。只在 Qt 主线程操作窗口。"""

from __future__ import annotations

import logging
import sys
import threading
import time
from dataclasses import dataclass

import cv2
import numpy as np
from PySide6.QtCore import QObject, QPointF, QRectF, Qt, QTimer, Signal, Slot
from PySide6.QtGui import QColor, QFont, QImage, QPainter, QPen, QPolygonF
from PySide6.QtWidgets import QApplication, QWidget

from .local_grid import LocalMap

_LOG = logging.getLogger(__name__)
_W, _H = 348, 335
_WALK, _WALL, _AIM = "#59e7c2", "#ff8064", "#ffdc62"
_BG = np.array(
    [
        [21, 29, 39],
        [16, 86, 83],
        [126, 55, 46],
        [50, 62, 76],
        [22, 66, 67],
        [77, 40, 42],
    ],
    np.uint8,
)
_EDGE = ((0, 0, 0), (65, 202, 172), (255, 130, 99))
_LABELS = {
    "wait": "观察",
    "stop": "停步",
    "fight": "战斗",
    "attack": "普攻",
    "ultimate": "终结技",
    "special": "特殊技",
    "use": "交互",
    "click": "确认",
}


@dataclass(frozen=True)
class Snapshot:
    model: LocalMap | None
    key: str
    label: str
    side: str
    phase: str
    target: int | None
    distance: float | None
    cans: tuple
    stairs: int | None
    steer: float

    @classmethod
    def make(cls, model, frame, action, nav):
        wall = getattr(nav, "wall", None)
        side = getattr(wall, "side", "") if frame.passage is not None else ""
        key = action.key if action.kind == "move" else ""
        if key:
            label = "+".join(key.upper()) + ("+Shift" if action.sprint else "")
        elif action.kind == "turn":
            label = "左转" if action.value < 0 else "右转"
        else:
            label = _LABELS.get(action.kind, "观察")
        pin = getattr(nav, "last", None)
        if pin not in frame.targets:
            pin = next((t for t in frame.targets if t.kind == "距离"), None)
        phase = getattr(wall, "phase", "")
        if "能量罐" in action.note:
            phase, side = "清理罐体", ""
        elif action.kind == "fight":
            phase, side = "战斗中", ""
        elif frame.passage and frame.passage.closed and frame.stairs is None:
            phase, side = ("复核横挡" if action.kind == "wait" else "前方封闭"), ""
        elif not phase:
            phase = "跟随路标" if pin else ("道路探索" if frame.road else "观察")
        return cls(
            model,
            key,
            label,
            side,
            phase,
            pin.x if pin else None,
            pin.metres if pin else None,
            frame.canisters,
            frame.stairs,
            action.steer,
        )


def _pixels(state, edges=None):
    # 与原代价格子同色分区，未知区域用斜线。连线不穿过已知的高风险格。
    img = _BG[state]
    y, x = np.indices(state.shape)
    img[(state == 0) & ((x + y) % 9 < 2)] = (35, 46, 59)
    img[(state == 4) & ((x + y) % 7 < 2)] = (69, 144, 131)
    img[(state == 5) & ((x + y) % 9 < 2)] = (150, 71, 60)
    if edges is not None:
        line = (edges > 30) & (state != 0)
        img[(edges > 55) & (state == 0)] = (75, 91, 107)
        img[line] = (np.minimum(255, img[line].astype(np.int16) + 72)).astype(np.uint8)
    for i in (1, 2):
        mask = (state == i).astype(np.uint8)
        outlines = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)[0]
        cv2.drawContours(img, outlines, -1, _EDGE[i], 1, cv2.LINE_AA)
    h, w = state.shape
    return QImage(img.data, w, h, img.strides[0], QImage.Format.Format_RGB888).copy()


def _text(
    p,
    x,
    y,
    w,
    h,
    text,
    size=13,
    color="#e4eff5",
    align=Qt.AlignmentFlag.AlignLeft,
    bold=False,
):
    font = QFont(
        "Microsoft YaHei UI" if sys.platform == "win32" else "Noto Sans CJK SC"
    )
    font.setPixelSize(size)
    font.setBold(bold)
    p.setFont(font)
    p.setPen(QColor(color))
    p.drawText(QRectF(x, y, w, h), align | Qt.AlignmentFlag.AlignVCenter, text)


def _grid(p, snap):
    model = snap.model
    x0, y0, dx, dy = 12, 132, 12, 10
    zone = QRectF(x0, y0, 324, 170)
    state = model.state[::-1].repeat(dy, axis=0).repeat(dx, axis=1)
    p.drawImage(zone, _pixels(state))
    p.setPen(QPen(QColor(191, 220, 242, 29), 0.65))
    for x in range(x0, x0 + 325, dx):
        p.drawLine(x, y0, x, y0 + 170)
    for y in range(y0, y0 + 171, dy):
        p.drawLine(x0, y, x0 + 324, y)

    def point(x, z):
        return QPointF(x0 + dx * (x + 0.5), y0 + dy * (16.5 - z))

    start = point(13, 0) - QPointF(0, 7)
    # 白线是候选路径。只给实际进入绕障的方向着色，未知格画虚线，碰到障碍即截断。
    if snap.phase != "战斗中":
        for side, trace in (("a", model.left), ("d", model.right)):
            pos = start
            for x, z in trace:
                cell = model.state[z, x]
                if cell in (2, 5):
                    break
                dest = point(x, z)
                if z == 0:
                    dest -= QPointF(0, 7)
                ink = QColor(_AIM) if side == snap.side else QColor(219, 234, 252, 165)
                pen = QPen(ink, 2.6 if side == snap.side else 1.7)
                if cell != 1:
                    pen.setStyle(Qt.PenStyle.DashLine)
                p.setPen(pen)
                p.drawLine(pos, dest)
                pos = dest
    # 路标三角只表达横向方位，不把 OCR 距离伪装成已经测量的世界坐标。
    if snap.target is not None:
        u = x0 + max(7, min(317, snap.target * 324 / 1920))
        p.setBrush(QColor("#ffffff"))
        p.setPen(Qt.PenStyle.NoPen)
        p.drawPolygon(
            QPolygonF(
                [QPointF(u - 5, y0 + 1), QPointF(u + 5, y0 + 1), QPointF(u, y0 + 8)]
            )
        )
    if snap.key:
        sx = int("d" in snap.key) - int("a" in snap.key)
        sz = int("w" in snap.key) - int("s" in snap.key)
        # 后退指令指向视野外。起点略往前移，给箭头留出空间。
        base = start
        if snap.key == "w" and snap.steer:
            sx = max(-0.55, min(0.55, snap.steer / 30))
        vec = QPointF(sx * 32, -sz * (31 if sz >= 0 else 9))
        tip = base + vec
        u = vec / max(1, vec.manhattanLength())
        n = QPointF(-u.y(), u.x())
        p.setPen(QPen(QColor("#161b20"), 5))
        p.drawLine(base, tip)
        p.setPen(QPen(QColor(_AIM), 3))
        p.drawLine(base, tip)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(_AIM))
        p.drawPolygon(
            QPolygonF([tip + u * 3, tip - u * 8 + n * 6, tip - u * 8 - n * 6])
        )
    p.setBrush(QColor("white"))
    p.setPen(QPen(QColor("#0a1421"), 2))
    p.drawEllipse(start, 5.3, 5.3)


def paint_map(p, snap):
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    p.setPen(QPen(QColor("#455567"), 1))
    p.setBrush(QColor(9, 16, 25, 245))
    p.drawRoundedRect(QRectF(0.5, 0.5, _W - 1, _H - 1), 12, 12)
    _text(p, 13, 4, 95, 29, "局部通行图", 15, "#f5fbff", bold=True)
    _text(p, 110, 4, 78, 29, snap.phase, 13, "#aabdd0")
    if snap.distance is not None:
        _text(
            p,
            179,
            4,
            65,
            29,
            f"{snap.distance:g} m",
            13,
            "#dbeafb",
            Qt.AlignmentFlag.AlignRight,
        )
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(QColor("#363222"))
    p.drawRoundedRect(QRectF(254, 7, 82, 23), 6, 6)
    _text(p, 254, 6, 82, 24, snap.label, 13, _AIM, Qt.AlignmentFlag.AlignCenter, True)
    if snap.model is not None:
        front = snap.model.front
        if front is not None:
            p.drawImage(
                QRectF(12, 37, 324, 88), _pixels(front[:, :, 0], front[:, :, 1])
            )
            if snap.stairs is not None:
                x = max(31, min(316, 12 + snap.stairs * 324 / 1920))
                p.fillRect(QRectF(x - 18, 39, 36, 18), QColor("#0e2233"))
                _text(
                    p,
                    x - 18,
                    38,
                    36,
                    19,
                    "阶?",
                    12,
                    "#93d6ff",
                    Qt.AlignmentFlag.AlignCenter,
                    True,
                )
            for x, y, h in snap.cans:
                if 300 < y < 1032:
                    p.setBrush(Qt.BrushStyle.NoBrush)
                    p.setPen(QPen(QColor(_AIM), 1.8))
                    rad = max(7, min(18, h * 0.34))
                    p.drawEllipse(
                        QPointF(12 + x * 324 / 1920, 37 + (y - 300) * 88 / 732),
                        rad,
                        rad,
                    )
        _grid(p, snap)
    else:
        p.fillRect(QRectF(12, 37, 324, 265), QColor("#151d27"))
        _text(
            p,
            12,
            115,
            324,
            80,
            "地面特征不足，等待新画面",
            15,
            "#c6d3de",
            Qt.AlignmentFlag.AlignCenter,
        )
    for x, c, name in (
        (13, _WALK, "估计可走"),
        (83, _WALL, "障碍/阻断"),
        (174, "#75859a", "未判明"),
        (245, _AIM, "当前动作"),
    ):
        p.fillRect(QRectF(x, 315, 8, 8), QColor(c))
        _text(p, x + 13, 305, 73, 26, name, 12, "#d2deeb")


def with_map(rgb, snap):
    """同一份快照在独立 QImage 上绘制，不读桌面、不在工作线程操作 QWidget。"""
    if not isinstance(QApplication.instance(), QApplication):
        return None
    panel = QImage(_W, _H, QImage.Format.Format_RGB888)
    panel.fill(QColor(9, 16, 25))
    p = QPainter(panel)
    try:
        paint_map(p, snap)
    finally:
        p.end()
    buf = np.frombuffer(panel.constBits(), np.uint8, count=panel.sizeInBytes())
    pixels = buf.reshape(_H, panel.bytesPerLine())[:, : _W * 3].reshape(_H, _W, 3)
    out = rgb.copy()
    top, left = 125, 1920 - 18 - _W
    out[top : top + _H, left : left + _W] = pixels
    return out


class _Panel(QWidget):
    def __init__(self):
        w = Qt.WindowType
        super().__init__(
            None,
            w.Tool
            | w.FramelessWindowHint
            | w.WindowStaysOnTopHint
            | w.WindowTransparentForInput
            | w.WindowDoesNotAcceptFocus,
        )
        for flag in (
            Qt.WidgetAttribute.WA_TranslucentBackground,
            Qt.WidgetAttribute.WA_ShowWithoutActivating,
            Qt.WidgetAttribute.WA_TransparentForMouseEvents,
        ):
            self.setAttribute(flag)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.snap = None
        self.expire = QTimer(self)
        self.expire.setSingleShot(True)
        self.expire.timeout.connect(self.hide)
        self.click_through = False

    def display(self, rect, snap):
        x, y, width, height = rect
        # Windows 上游戏客户区使用物理像素。按窗口右上角所在显示器换算 Qt 逻辑坐标。
        screen = QApplication.primaryScreen()
        for item in QApplication.screens():
            g = item.geometry()
            ratio = item.devicePixelRatio()
            if (
                g.x() <= x + width - 10 < g.x() + g.width() * ratio
                and g.y() <= y + height * 0.15 < g.y() + g.height() * ratio
            ):
                screen = item
                break
        g = screen.geometry()
        ratio = max(1.0, screen.devicePixelRatio())
        scale = min(width / 1920, height / 1080)
        size = round(_W * scale / ratio)
        left = round(g.x() + (x + width - 18 * scale - g.x()) / ratio) - size
        top = round(g.y() + (y + 125 * scale - g.y()) / ratio)
        self.setGeometry(left, top, size, round(_H * scale / ratio))
        self.snap = snap
        if not self.isVisible():
            self.show()
        if sys.platform == "win32" and not self.click_through:
            self.click_through = True
            try:
                from one_dragon_qt.overlay.utils.win32_utils import (
                    set_window_click_through,
                )

                # 保留鼠标穿透。让桌面截图正常采集本窗口。
                set_window_click_through(int(self.winId()), True)
            except (ImportError, AttributeError, OSError):
                _LOG.debug("[HDD] 沿用 Qt 窗口鼠标穿透")
        self.update()
        self.expire.start(1500)

    def paintEvent(self, event):
        if self.snap is None:
            return
        p = QPainter(self)
        try:
            p.scale(self.width() / _W, self.height() / _H)
            paint_map(p, self.snap)
        finally:
            p.end()


class MapOverlay(QObject):
    """仅排队一次，忙时用新图替换旧图。暂停、退场和停止会丢弃待绘制帧。"""

    wake = Signal()

    def __init__(self):
        super().__init__()
        app = QApplication.instance()
        if not isinstance(app, QApplication):
            raise RuntimeError("没有 Qt 图形界面")
        self._lock = threading.Lock()
        self._pending = self._closed = False
        self._next = self._panel = None
        self.moveToThread(app.thread())
        self.wake.connect(self._take, Qt.ConnectionType.QueuedConnection)
        # 应用任务先于排队的关闭事件释放时，保留桥接对象直至窗口销毁。
        self._keepalive = self

    def _queue(self, value, closing=False):
        with self._lock:
            if self._closed:
                return
            self._closed = closing
            self._next = value
            if self._pending:
                return
            self._pending = True
        self.wake.emit()

    def push(self, rect, model, frame, action, nav):
        if rect is None or rect.width < 1 or rect.height < 1:
            self.hide()
            return
        self._queue(
            (
                time.monotonic(),
                (rect.x1, rect.y1, rect.width, rect.height),
                Snapshot.make(model, frame, action, nav),
            )
        )

    def hide(self):
        self._queue(None)

    def close(self):
        self._queue(None, True)

    @Slot()
    def _take(self):
        with self._lock:
            item, closed = self._next, self._closed
            self._pending = False
            self._next = None
        try:
            if item is None or time.monotonic() - item[0] > 1.2:
                if self._panel:
                    self._panel.hide()
                    if closed:
                        self._panel.deleteLater()
                        self._panel = None
                if closed:
                    self._keepalive = None
                    self.deleteLater()
                return
            if self._panel is None:
                self._panel = _Panel()
            self._panel.display(item[1], item[2])
        except Exception:
            _LOG.warning("[HDD] 通行图绘制失败，关闭显示，寻路继续", exc_info=True)
            if not closed:
                self.close()
