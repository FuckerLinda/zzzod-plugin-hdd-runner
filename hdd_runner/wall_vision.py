"""从角色两侧提取路口特征，用成组的台阶边缘寻找楼梯入口。"""

from __future__ import annotations

import cv2
import numpy as np


def view_sample(signature) -> tuple[int, ...]:
    # 使用识别移动时已裁去人物的背景。保留两侧各 4×4 格亮度，舍去下方日志。
    thumb = cv2.resize(signature[:48], (8, 4), interpolation=cv2.INTER_AREA)
    return tuple(int(n) for n in thumb.flat)


def stair_x(rgb) -> int | None:
    """返回楼梯候选中心的横坐标。只用于已受阻路线，不直接触发移动。"""
    # 不看远处横梁、底部按钮以及日志，运算在半分辨率下进行。
    small = cv2.resize(rgb[280:844, 96:1824], (864, 282), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY)
    edges = cv2.Canny(cv2.GaussianBlur(gray, (3, 3), 0), 32, 85)
    edges[232:, :220] = 0
    edges[245:, 810:] = 0
    lines = cv2.HoughLinesP(edges, 1, np.pi / 180, 34, minLineLength=44, maxLineGap=8)
    if lines is None:
        return None
    steps, rails = [], []
    for x, y, u, v in lines[:, 0, :].tolist():
        if u - x < 35:
            continue
        slope = (v - y) / (u - x)
        if abs(slope) <= 0.23:
            steps.append((x, u, slope, y - x * slope))
        elif 0.32 <= abs(slope) < 2.4 and abs(v - y) >= 45:
            rails.append(((x + u) / 2, (y + v) / 2, slope))
    if len(steps) < 5:
        return None
    best = None
    # 人物正好遮住入口时，踏板分成两小段。仅在中央一列增加配对的候选，
    # 两段的斜率及外推到中心的高度均需相符，仍要求整组五级台阶通过下方检查。
    lhs = [(x, u, m, b) for x, u, m, b in steps if 307 <= u < 432]
    rhs = [(x, u, m, b) for x, u, m, b in steps if 432 < x <= 557]
    joined = []
    for x, u, m, b in lhs:
        for start, end, slope, offset in rhs:
            if start - u > 198 or abs((u + start) / 2 - 432) > 58:
                continue
            if abs(m - slope) < 0.045 and abs((m - slope) * 432 + b - offset) < 5:
                joined.append((x, end, (m + slope) / 2, (b + offset) / 2))
    # 台阶在同一列有重叠，近似平行，间距随透视缓慢变化。合并一道踏板的双边。
    for col in (*range(48, 840, 36), 432):
        segments = joined if col == 432 else steps
        rows = sorted(
            (m * col + b, m) for x, u, m, b in segments if x + 9 <= col <= u - 9
        )
        merged = []
        for y, m in rows:
            if not merged or y - merged[-1][0] > 5:
                merged.append((y, m))
        for i in range(len(merged) - 4):
            band = merged[i : i + 5]
            ys, slopes = zip(*band)
            gaps = [b - a for a, b in zip(ys, ys[1:])]
            if (
                ys[-1] < 105
                or ys[-1] - ys[0] < 37
                or max(gaps) > 42
                or max(gaps) > min(gaps) * 2.15
                or gaps[-1] < gaps[0] * 0.7
                or max(slopes) - min(slopes) > 0.105
            ):
                continue
            # 同组线段共同覆盖的区间用于估计入口宽度和中心。斜扶手只加分。
            spans = [
                (x, u)
                for x, u, m, b in segments
                if x <= col <= u
                and abs(m - slopes[2]) < 0.11
                and min(abs(m * col + b - y) for y in ys) < 3
            ]
            if len(spans) < 5:
                continue
            left = sorted(x for x, _ in spans)[len(spans) // 2]
            right = sorted(u for _, u in spans)[len(spans) // 2]
            if right - left < 68:
                continue
            center = (left + right) // 2
            rail = any(
                0 < (x - center) * m
                and abs(x - center) < (right - left) / 2 + 95
                and ys[0] - 80 < y < ys[-1] + 45
                for x, y, m in rails
            )
            score = (
                min(right - left, 220) + (50 if rail else 0) + (ys[-1] - ys[0]) * 0.4
            )
            if best is None or score > best[0]:
                best = score, center
    return None if best is None else int(best[1] * 2 + 96)


class WallMotion:
    """仅在固定朝向绕行时跟踪角色两侧的背景。无可靠角点时交由路标和画面差分判断。"""

    def __init__(self):
        self.clear()
        self.mask = np.zeros((270, 480), np.uint8)
        self.mask[68:189, 18:173] = 255
        self.mask[82:192, 304:461] = 255

    def clear(self):
        self.gray = None
        self.flow = ()
        self.stamp = -1.0

    def sample(self, img, stamp: float) -> bool | None:
        self.flow = ()
        if stamp <= self.stamp:
            return None
        gray = cv2.cvtColor(
            cv2.resize(img, (480, 270), interpolation=cv2.INTER_AREA),
            cv2.COLOR_RGB2GRAY,
        )
        old = self.gray if stamp - self.stamp <= 1.25 else None
        self.gray, self.stamp = gray, stamp
        if old is None:
            return None
        points = cv2.goodFeaturesToTrack(old, 160, 0.009, 7, mask=self.mask)
        if points is None or len(points) < 14:
            return None
        # 前后向检验剔除遮挡、火花和错误匹配。
        args = dict(winSize=(19, 19), maxLevel=3)
        end, ok, err = cv2.calcOpticalFlowPyrLK(old, gray, points, None, **args)
        back, valid, _ = cv2.calcOpticalFlowPyrLK(gray, old, end, None, **args)
        p = points[:, 0]
        keep = (
            (ok[:, 0] == 1)
            & (valid[:, 0] == 1)
            & (err[:, 0] < 23)
            & (np.linalg.norm(back[:, 0] - p, axis=1) < 1.4)
        )
        if keep.sum() < max(12, len(p) * 0.3):
            return None
        motion = np.linalg.norm(end[keep, 0] - p[keep], axis=1)
        if np.mean(motion < 0.65) > 0.76:
            return False
        # 单侧的局部动作不能证明人物向前移动。
        left = p[keep, 0] < 240
        if min(left.sum(), (~left).sum()) >= 5:
            vectors = end[keep, 0, 0] - p[keep, 0]
            self.flow = tuple(
                round(float(np.median(vectors[region])), 2) for region in (left, ~left)
            )
        if all(
            zone.sum() >= 4 and np.median(motion[zone]) > 1.25 for zone in (left, ~left)
        ):
            return True
        return None
