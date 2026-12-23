"""在标准 RGB 截图中识别残血槽和人物周围的方向提示。这里只提取候选。"""

from __future__ import annotations

import cv2
import numpy as np

from .schema import Point


def depleted_track(crop, x: int, y: int, w: int, h: int) -> bool:
    """短绿色块本身不够。按高度在右侧找有分隔线的双槽，或被淡化的槽体。"""
    if x < 2 or y < h // 2 or y + h * 1.6 >= crop.shape[0]:
        return False
    start = max(int(1.95 * h), w + int(0.24 * h))
    end = start + int(h * 1.95)
    if x + end > crop.shape[1]:
        return False
    cap = crop[y : y + h, x : x + w].astype(np.int16)
    green = cap[:, :, 1] - np.maximum(cap[:, :, 0], cap[:, :, 2])
    if np.count_nonzero(green >= 23) < 0.14 * w * h or green.max() < 35:
        return False
    pad = h // 2
    patch = crop[y - pad : y + h + pad + 1, x : x + end]
    gray = cv2.cvtColor(patch, cv2.COLOR_RGB2GRAY)[:, start:].astype(np.int16)

    def row(ratio):
        return gray[pad + round((h - 1) * ratio)]

    # 两条平行的亮槽，上、下边和分隔线较暗。允许下槽有颜色或为空。
    a, b, c, d, e = (row(v) for v in (-0.13, 0.19, 0.49, 0.8, 1.13))
    parallel = (b - a >= 16) & (b - c >= 16) & (d - c >= 16) & (d - e >= 16)
    if parallel.mean() >= 0.57 and np.median(c) < 105:
        return True
    # 透明度高时槽格会混入背景色。横条仍比上下两侧暗，左下有一段相对偏黄的副槽。
    body = gray[pad + int(0.23 * h) : pad + int(0.85 * h)]
    darkness = np.minimum(row(-0.27), row(1.27)) - np.median(body, axis=0)
    if np.mean(darkness >= 11) < 0.60 or np.std(body) > 14:
        return False
    strip = patch[pad : pad + h].astype(np.int16)
    tone = strip[:, :, 0] - strip[:, :, 2]
    base = np.median(tone[:, start:])
    # 叠在蓝绿色背景上时，黄色副槽的红分量可能仍低于蓝分量。
    # 与同一槽体的底色比较，避开固定的黄色阈值。
    gold = (tone > base + 28) & (strip[:, :, 1] - strip[:, :, 2] >= 8)
    lower = gold[h // 2 :, w : max(w + 1, round(h * 2.85))]
    return (
        np.count_nonzero(lower) >= max(5, round(0.075 * h * h))
        and np.max(lower.sum(axis=1)) >= 0.32 * h
    )


def direction_markers(rgb) -> tuple[Point, ...]:
    """检测人物周围深边灰心的三角形和凸四边形。避开技能区和任务栏。"""
    left, top = 492, 485
    region = rgb[top:984, left:1420]
    if not region.size:
        return ()
    gray = cv2.cvtColor(region, cv2.COLOR_RGB2GRAY)
    found = []
    for threshold in (48, 74, 40):
        contours, hierarchy = cv2.findContours(
            cv2.inRange(gray, 0, threshold), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE
        )
        if hierarchy is None:
            continue
        for i, contour in enumerate(contours):
            if hierarchy[0, i, 3] < 0:
                continue
            x, y, w, h = cv2.boundingRect(contour)
            if not (14 <= w <= 60 and 14 <= h <= 60 and max(w, h) <= 2.7 * min(w, h)):
                continue
            area = cv2.contourArea(contour)
            if not (180 <= area <= 1450 and 0.36 * w * h < area < 0.94 * w * h):
                continue
            poly = cv2.approxPolyDP(contour, cv2.arcLength(contour, True) * 0.047, True)
            if (
                len(poly) not in (3, 4)
                or not cv2.isContourConvex(poly)
                or cv2.contourArea(poly) < (0.7 if len(poly) == 3 else 0.78) * area
            ):
                continue
            xy = poly[:, 0].astype(np.float32)
            center = xy.mean(axis=0)
            if any(
                abs(left + center[0] - u) < 16 and abs(top + center[1] - v) < 16
                for u, v in found
            ):
                continue
            # 沿各边向内、外取样。圆角三角形的内轮廓比外框细，边缘更靠外。
            radial = xy - center
            pts = np.concatenate(
                [
                    radial * (1 - r) + np.roll(radial, 1, axis=0) * r
                    for r in (0.25, 0.50, 0.75)
                ]
            )
            inside = np.rint(center + pts * 0.56).astype(int)
            triangle = len(poly) == 3
            rim = np.rint(center + pts * (1.35 if triangle else 1.18)).astype(int)
            outside = np.rint(center + pts * (2.05 if triangle else 1.70)).astype(int)
            if (
                outside.min() < 0
                or outside[:, 0].max() >= gray.shape[1]
                or outside[:, 1].max() >= gray.shape[0]
            ):
                continue
            inner = region[inside[:, 1], inside[:, 0]].astype(np.int16)
            lum = gray[inside[:, 1], inside[:, 0]].astype(np.int16)
            edge = gray[rim[:, 1], rim[:, 0]].astype(np.int16)
            surround = gray[outside[:, 1], outside[:, 0]].astype(np.int16)
            if not (
                63 <= np.median(lum) <= 200
                and np.std(lum) < 23
                and np.median(np.ptp(inner, axis=1)) <= 55
                and np.count_nonzero(surround - edge >= 13) >= (5 if triangle else 7)
                and np.count_nonzero((lum - edge >= 30) & (edge <= 80))
                >= (7 if triangle else 10)
            ):
                continue
            found.append(
                (round(float(center[0])) + left, round(float(center[1])) + top)
            )
    return tuple(found[:4])
