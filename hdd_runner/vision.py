"""纯视觉辅助函数，输入为一条龙归一化的 RGB 1920×1080 画面。"""

from __future__ import annotations

import re
import unicodedata

import cv2
import numpy as np

from .schema import Point, Target, Word, clean
from .signals import depleted_track


def band_percent(rgb, y: int) -> int:
    """青蓝、橙红、玫红等选中底条均可。彩色类型文字只占左侧一小块。"""
    strip = rgb[max(y - 24, 0) : y + 24, 990:1450]
    if strip.shape[:2] != (48, 460):
        return 0
    top = strip.max(axis=2)
    saturated = (top >= 104) & ((top - strip.min(axis=2)) >= 64)
    # 条状背景应至少覆盖 4/5 个区块。不要把局部彩色字或下方遮挡当高亮。
    blocks = saturated.reshape(48, 5, 92).mean(axis=(0, 2))
    if (blocks > 0.32).sum() < 4:
        return 0
    return int(round(100 * float(saturated.mean())))


def highlighted(rgb, y: int) -> bool:
    return band_percent(rgb, y) >= 49


def badge_states(rgb, y: int) -> str:
    """先验证 3 个圆形标记的位置和纹理，再看颜色。黑底或缺图标一律是未知。"""
    if not 190 <= y <= 881:
        return "???"
    part = rgb[y - 38 : y + 38, 1613:1831]
    if part.shape[:2] != (76, 218):
        return "???"
    cvgray = cv2.cvtColor(part, cv2.COLOR_RGB2GRAY)
    circles = cv2.HoughCircles(
        cvgray,
        cv2.HOUGH_GRADIENT,
        dp=1,
        minDist=52,
        param1=52,
        param2=12,
        minRadius=21,
        maxRadius=32,
    )
    if circles is None:
        return "???"
    out = []
    for expected in (43, 109, 175):
        candidates = [
            (round(float(x)), round(float(v)))
            for x, v, r in circles[0]
            if abs(x - expected) <= 9 and abs(v - 38) <= 10
        ]
        if len(candidates) != 1:
            out.append("?")
            continue
        x, cy = candidates[0]
        core = part[cy - 14 : cy + 15, x - 14 : x + 15]
        peak = core.max(axis=2)
        span = peak - core.min(axis=2)
        if ((span > 54) & (peak > 105)).mean() > 0.16:
            out.append("亮")
        elif (
            (span > 38).mean() < 0.075
            and (peak > 140).mean() < 0.04
            and (peak < 27).mean() > 0.15
            and ((peak >= 44) & (peak <= 136)).mean() > 0.22
        ):
            out.append("灰")
        else:
            out.append("?")
    return "".join(out)


def bar_groups(rgb) -> tuple[tuple[Point, ...], tuple[Point, ...]]:
    """检测绿黄渐变、深色描边的敌人短血条，跳过队伍栏和右上任务栏。"""
    crop = rgb[130:830, 60:1860]
    hsv = cv2.cvtColor(crop, cv2.COLOR_RGB2HSV)
    mask = cv2.inRange(hsv, (30, 95, 90), (88, 255, 255))
    stats = cv2.connectedComponentsWithStats(mask)[2]
    out, short = [], []
    for x, y, w, h, area in stats[
        (stats[:, 2] >= 4)
        & (stats[:, 2] <= 248)
        & (stats[:, 3] >= 5)
        & (stats[:, 3] <= 26)
    ]:
        x, y, w, h, area = map(int, (x, y, w, h, area))
        if y <= 5 or (x > 1400 and y < 210) or (x < 390 and y < 112):
            continue
        center = (60 + x + w // 2, 130 + y + h // 2)
        if (
            6 <= h <= 26
            and 0.25 * h <= w <= 3.7 * h
            and area >= 0.3 * w * h
            and depleted_track(crop, x, y, w, h)
        ):
            short.append(center)
            continue
        if not (
            34 <= w <= 248
            and 5 <= h <= 24
            and 3.7 * h <= w <= 18 * h
            and 0.22 * w * h <= area
        ):
            continue
        band = mask[y : y + h, x : x + w]
        # 文字或几何贴图很少同时具备细长的连续实心段和上下深色边缘。
        if (band > 0).sum(axis=1).max() < 0.72 * w:
            continue
        # 血条上侧贯通，左端向下突出，血量足时从绿向黄过渡。
        # 纯色矩形灯带和进度条也会通过前面的长宽比与边框检查。
        m = band > 0
        lower = m[h // 2 :]
        foot = lower[:, : w // 3].mean() > 0.24 and lower[:, w // 2 :].mean() < 0.25
        hue = hsv[y : y + h, x : x + w, 0]
        left = hue[:, : w // 3][m[:, : w // 3]]
        right = hue[:, -int(w // 3) :][m[:, -int(w // 3) :]]
        if not left.size or not right.size:
            continue
        start = float(np.median(left))
        if not 47 <= start <= 79 or not (foot or start - np.median(right) >= 10):
            continue
        border = np.r_[crop[y - 5 : y, x : x + w], crop[y + h : y + h + 4, x : x + w]]
        if np.mean(np.max(border, axis=2) < 132) < 0.48:
            continue
        out.append(center)
    return tuple(out), tuple(short)


def health_bars(rgb) -> list[Point]:
    normal, short = bar_groups(rgb)
    return [*normal, *short]


def read_metres(text: str) -> float | None:
    s = unicodedata.normalize("NFKC", text).lower().replace(" ", "").strip("<>◀▶○●")
    m = re.fullmatch(r"(\d{1,3}(?:[.,]\d{1,2})?)(?:m|米)", s)
    if m:
        n = float(m.group(1).replace(",", "."))
        if 0.1 <= n <= 450:
            return n
    return None


def collect_targets(detections, words: list[Word]) -> tuple[Target, ...]:
    """定位点在距离文字左侧。敌人等级可能也会被 YOLO 识别为距离。"""
    found = []
    used = set()
    for box in detections:
        x, y = map(int, box.center)
        tag = box.detect_class.class_name
        conf = round(float(box.score), 3)
        if not (110 <= x <= 1790 and 138 <= y <= 858) or (x > 1490 and y < 340):
            continue
        # 终结技图标偶尔会被模型当作感叹号，不能让它中断绕行。
        if tag == "0000-感叹号" and conf >= 0.72 and not (x >= 1715 and y >= 757):
            found.append(Target(x, y, "交互点", conf))
        if tag != "0001-距离" or conf < 0.55:
            continue
        near = [
            (abs(w.y - y) * 2 + abs(w.x - x - 70), i, w)
            for i, w in enumerate(words)
            if -55 < w.x - x < 170
            and (abs(w.y - y) < 62 or (abs(w.x - x) < 50 and 62 <= w.y - y <= 80))
            and w.score >= 0.62
        ]
        match = next(
            (
                (i, read_metres(w.text))
                for _, i, w in sorted(near)
                if read_metres(w.text) is not None
            ),
            None,
        )
        if match:
            used.add(match[0])
            found.append(Target(x, y, "距离", conf, match[1]))
        elif conf >= 0.84 and not any(
            re.fullmatch(r"(?:lv|等级)?\d+(?:级)?", clean(w.text)) for _, _, w in near
        ):
            found.append(Target(x, y, "距离", conf))
    for i, w in enumerate(words):
        d = read_metres(w.text)
        if (
            i not in used
            and w.score >= 0.83
            and d is not None
            and 155 <= w.x <= 1820
            and 140 <= w.y <= 850
            and not (w.x > 1490 and w.y < 340)
        ):
            found.append(Target(w.x - 62, w.y, "距离", round(w.score, 3), d))
    return tuple(found)


def scene_signature(rgb):
    # 忽略角色待机动画、字幕、任务条，比较角色两侧的场景变化。
    parts = np.hstack((rgb[325:790, 280:729], rgb[325:790, 1190:1639]))
    return cv2.resize(
        cv2.cvtColor(parts, cv2.COLOR_RGB2GRAY), (100, 54), interpolation=cv2.INTER_AREA
    )


def scene_changed(prev, cur) -> bool:
    return prev is None or float(np.mean(cv2.absdiff(prev, cur) > 12)) > 0.12


def briefing_badge(rgb) -> tuple[int, int] | None:
    """挑战说明下方的绿色勾选图标。先做小区域筛选，战斗中无需每帧跑 OCR。"""
    region = rgb[550:766, 766:924]
    mask = cv2.inRange(
        cv2.cvtColor(region, cv2.COLOR_RGB2HSV), (36, 104, 84), (88, 255, 255)
    )
    candidates = []
    for x, y, w, h, area in cv2.connectedComponentsWithStats(mask)[2][1:]:
        if not (
            23 <= w <= 44
            and abs(int(w) - int(h)) <= 6
            and 0.40 <= area / (w * h) <= 0.83
        ):
            continue
        cx, cy = 766 + int(x + w // 2), 550 + int(y + h // 2)
        # 暗色横幅横跨屏幕，说明文字在按钮上方，避免误认血条或场景特效。
        panel = rgb[cy - 176 : cy - 40 : 4, 245:1675:4]
        if (panel.max(axis=2) < 100).mean() > 0.64:
            candidates.append((cx, cy))
    return candidates[0] if len(candidates) == 1 else None


def result_ribbon(rgb) -> bool:
    """只用于触发进一步识别，黄色本身不足以证明胜利。"""
    part = rgb[30:93, 60:1120]
    mask = cv2.inRange(
        cv2.cvtColor(part, cv2.COLOR_RGB2HSV), (14, 105, 130), (37, 255, 255)
    )
    return any(
        146 <= w <= 330 and 18 <= h <= 48 and area > 1400
        for x, y, w, h, area in cv2.connectedComponentsWithStats(mask)[2][1:]
    )
