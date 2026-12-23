"""副本场景内的提示。坐标相对标准 1920×1080 画面，不点击场景文字。"""

from __future__ import annotations

from dataclasses import replace

import cv2
import numpy as np

from .schema import Target, Word, clean


def alert_word(words: list[Word]) -> str:
    """仅收明确的临场警报，排除任务栏、日志和推测性台词。"""
    for w in words:
        if not (w.score >= 0.79 and 135 <= w.x <= 1790 and 230 <= w.y <= 733):
            continue
        if w.x >= 1280 and w.y <= 385:
            continue
        s = clean(w.text)
        if any(
            t in s
            for t in (
                "没有",
                "无敌袭",
                "解除",
                "避免",
                "警惕",
                "小心",
                "防止",
                "如果",
                "击败",
                "目标",
                "结束",
            )
        ):
            continue
        for t in (
            "敌袭",
            "敌人来了",
            "有人闯入",
            "有入侵者",
            "发现入侵者",
            "快拦住",
            "干掉他们",
        ):
            if t in s:
                return t
    return ""


def bubble_boxes(rgb):
    """暗色矩形、白色文字、底部尖尾。尖尾才是空间指向，不能跟随字幕或调试标签。"""
    left, top = 110, 163
    gray = cv2.cvtColor(rgb[top:818, left:1810], cv2.COLOR_RGB2GRAY)
    # 压缩或缩放有时会使暗底接上周围阴影。分两档复核，避免重复读同一气泡。
    seen = []
    for threshold in (26, 34):
        for rect, tip in _bubble_boxes(gray, left, top, threshold):
            if not any(abs(tip[0] - x) < 16 and abs(tip[1] - y) < 15 for x, y in seen):
                seen.append(tip)
                yield rect, tip


def _bubble_boxes(gray, left, top, threshold):
    mask = cv2.inRange(gray, 0, threshold)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for c in contours:
        x, y, w, h = cv2.boundingRect(c)
        if not (
            83 <= w <= 501
            and 45 <= h <= 151
            and w >= 1.55 * h
            and h + y < gray.shape[0] - 1
            and 0.57 * w * h <= cv2.contourArea(c) <= 0.95 * w * h
        ):
            continue
        box = gray[y : y + h, x : x + w]
        full = np.flatnonzero((box <= threshold + 4).mean(axis=1) >= 0.77)
        if not full.size:
            continue
        body = int(full[-1]) + 1
        if not (6 <= h - body <= 25 and 33 <= body and (box[:body] >= 176).sum() >= 65):
            continue
        ys, xs = np.nonzero(box[body:] <= threshold + 4)
        if not (xs.size >= 32 and np.mean(abs(xs - w / 2) < 0.14 * w) >= 0.85):
            continue
        tail = (
            round(float(np.median(xs[ys >= 0.5 * (h - body)])))
            if ys.max() >= 0.5 * (h - body)
            else -1
        )
        if abs(tail - w / 2) > 0.12 * w:
            continue
        x += left
        y += top
        if x < 525 and y + body > 751:
            continue
        yield (x, y, x + w, y + body), (x + tail, y + h)


def guide_point(rect, tip, words: list[Word], near: bool) -> Target | None:
    a, b, c, d = rect
    lines = [w for w in words if a <= w.x < c and b <= w.y < d and w.score >= 0.65]
    msg = "".join(clean(w.text) for w in lines)
    if not any("\u4e00" <= s <= "\u9fff" for s in msg) or alert_word(lines):
        return None
    specific = any(
        k in msg
        for k in (
            "这里",
            "这边",
            "在这",
            "那边",
            "跟我",
            "靠近",
            "过来",
            "操作台",
            "控制台",
            "终端",
            "开关",
            "调查",
            "装置",
            "启动",
            "机关",
            "交互",
        )
    )
    if specific or (
        near and not any(k in msg for k in ("敌人", "战斗", "袭击", "进攻", "攻击"))
    ):
        return Target(*tip, "引导气泡", 0.68 if specific else 0.60)
    return None


def ring_position(rgb, target: Target) -> Target:
    """有些距离文字在圆形路标的正下方。找到亮心、暗环和亮边后改用圈心。"""
    if target.metres is None:
        return target
    left, top = max(target.x - 26, 0), max(target.y - 112, 0)
    gray = cv2.cvtColor(
        rgb[top : target.y - 10, left : target.x + 135], cv2.COLOR_RGB2GRAY
    )
    stats = cv2.connectedComponentsWithStats(cv2.inRange(gray, 160, 255))[2][1:]
    for x, y, w, h, area in stats:
        if not (
            13 <= w <= 32
            and 13 <= h <= 32
            and abs(int(w) - int(h)) <= 5
            and area >= 0.52 * w * h
        ):
            continue
        u, v = int(x + w // 2), int(y + h // 2)
        if not (abs(u + left - target.x - 62) < 38 and 32 <= target.y - v - top <= 85):
            continue
        angles = np.arange(16) * np.pi / 8
        directions = np.stack([np.cos(angles), np.sin(angles)], axis=1)

        def sample(radius):
            points = np.rint([u, v] + directions * radius).astype(int)
            points[:, 0] = points[:, 0].clip(0, gray.shape[1] - 1)
            points[:, 1] = points[:, 1].clip(0, gray.shape[0] - 1)
            return gray[points[:, 1], points[:, 0]]

        rad = (w + h) * 0.25
        if (sample(rad * 1.53) < 85).sum() >= 11 and any(
            (sample(rad * k) > 132).sum() >= 10 for k in (2.05, 2.22, 2.39)
        ):
            return replace(target, x=left + u, y=top + v)
    return target


def interaction_pin(rgb) -> Target | None:
    """当模型漏掉小感叹号时，复核冷色圆环、暗底、竖线和分离的圆点。"""
    left, top = 114, 138
    hsv = cv2.cvtColor(rgb[top:840, left:1790], cv2.COLOR_RGB2HSV)
    mask = cv2.inRange(hsv, (86, 69, 148), (143, 255, 255))
    stats = cv2.connectedComponentsWithStats(mask)[2][1:]
    for x, y, w, h, area in stats[
        (stats[:, 2] >= 4)
        & (stats[:, 2] <= 13)
        & (stats[:, 3] >= 9)
        & (stats[:, 3] <= 26)
    ]:
        if not (1.7 * w <= h <= 3.8 * w and area > 0.51 * w * h):
            continue
        u, v = int(x + w // 2), int(y + round(h * 0.73))
        if min(u, v, hsv.shape[1] - u, hsv.shape[0] - v) < h * 1.8 or (
            u + left > 1460 and v + top < 355
        ):
            continue
        if (mask[y + h : y + h + 3, x : x + w] > 0).mean() > 0.24 or (
            mask[y + h + 3 : y + h + 3 + w, x : x + w] > 0
        ).mean() < 0.30:
            continue
        angles = np.arange(20) * np.pi / 10
        dirs = np.stack([np.cos(angles), np.sin(angles)], axis=1)

        def test(r):
            xy = np.rint([u, v] + dirs * r * h).astype(int)
            return xy[:, 1], xy[:, 0]

        if np.count_nonzero(hsv[test(0.85)][..., 2] < 115) < 15:
            continue
        ring = np.stack([mask[test(z)] for z in (1.14, 1.22, 1.30, 1.38, 1.46)])
        if np.count_nonzero(ring.max(axis=0)) >= 15:
            return Target(left + u, top + v, "交互点", 0.81)
    return None
