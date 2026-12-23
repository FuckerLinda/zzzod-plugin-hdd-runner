"""仅在静止观察时跟踪局部运动，不将角色动作、镜头变化或闪光当作接近。"""

from __future__ import annotations

import cv2
import numpy as np

from .schema import Point


def _field_mask():
    # 三分之一分辨率，排除队伍/计分、任务提示、日志、按键和常见角色/邦布区域。
    m = np.zeros((360, 640), np.uint8)
    m[82:277, 15:625] = 255
    m[:128, 436:] = 0
    m[246:, :180] = 0
    m[247:, 565:] = 0
    m[109:, 251:389] = 0
    m[196:, 216:424] = 0
    return m


_FIELD = _field_mask()
_FLOW = dict(winSize=(19, 19), maxLevel=3)


def _groups(prev, cur):
    diff = cv2.absdiff(prev, cur)
    changed = cv2.bitwise_and(
        cv2.threshold(diff, 17, 255, cv2.THRESH_BINARY)[1], _FIELD
    )
    # 大范围明暗变化、镜头拖动，或全图只有几颗粒子。
    if not 45 <= cv2.countNonZero(changed) <= 0.12 * cv2.countNonZero(_FIELD):
        return []
    background = cv2.goodFeaturesToTrack(prev, 350, 0.008, 8, mask=_FIELD)
    if background is None or len(background) < 20:
        return []
    end, ok, _ = cv2.calcOpticalFlowPyrLK(prev, cur, background, None, **_FLOW)
    shift = np.linalg.norm((end - background).reshape(-1, 2), axis=1)
    if np.mean((ok[:, 0] == 1) & (shift < 0.95)) < 0.65:
        return []

    # 单独在变化区取角点，避免纹理丰富的背景占用全部名额。
    mask = cv2.bitwise_and(cv2.dilate(changed, np.ones((7, 7), np.uint8)), _FIELD)
    start = cv2.goodFeaturesToTrack(prev, 240, 0.006, 3, mask=mask)
    if start is None or len(start) < 5:
        return []
    end, ok, err = cv2.calcOpticalFlowPyrLK(prev, cur, start, None, **_FLOW)
    back, valid, _ = cv2.calcOpticalFlowPyrLK(cur, prev, end, None, **_FLOW)
    p = start[:, 0]
    q = end[:, 0]
    speed = np.linalg.norm(q - p, axis=1)
    good = (
        (ok[:, 0] == 1)
        & (valid[:, 0] == 1)
        & (err[:, 0] < 25)
        & (np.linalg.norm(back[:, 0] - p, axis=1) < 1.5)
        & (speed >= 1.3)
        & (speed < 60)
    )
    p, q = p[good], q[good]
    if len(p) < 5:
        return []
    xy = np.rint(q).astype(int)
    xy[:, 0] = xy[:, 0].clip(0, 639)
    xy[:, 1] = xy[:, 1].clip(0, 359)
    keep = _FIELD[xy[:, 1], xy[:, 0]] != 0
    p, q, xy = p[keep], q[keep], xy[keep]
    dots = np.zeros_like(diff)
    for x, y in xy:
        cv2.circle(dots, (int(x), int(y)), 7, 255, -1)
    n, labels = cv2.connectedComponents(dots)
    ids = labels[xy[:, 1], xy[:, 0]]
    groups = []
    for i in range(1, n):
        selected = ids == i
        if selected.sum() < 5:
            continue
        a, b = p[selected], q[selected]
        v = np.median(b - a, axis=0)
        scale = np.linalg.norm(v)
        consistent = np.linalg.norm(b - a - v, axis=1) <= max(2, scale * 0.55)
        if scale < 1.5 or consistent.sum() < 5 or consistent.mean() < 0.65:
            continue
        w, h = np.ptp(b[consistent], axis=0)
        if not (5 <= w <= 95 and 11 <= h <= 126 and w <= h * 2):
            continue
        center = np.median(b[consistent], axis=0)
        toward = (320, 266) - center
        if v[1] < -0.7 or v @ toward < 0.5 * scale * np.linalg.norm(toward):
            continue
        groups.append((center, v))
    return groups


class ApproachTracker:
    """两段运动必须来自同一位置，方向一致，且都朝向角色。"""

    def __init__(self):
        self.clear()

    def clear(self):
        self.gray = None
        self.stamp = -1.0
        self.groups = []

    def sample(self, img, stamp: float) -> Point | None:
        if self.gray is not None and stamp <= self.stamp:
            return None
        gray = cv2.cvtColor(
            cv2.resize(img, (640, 360), interpolation=cv2.INTER_AREA),
            cv2.COLOR_RGB2GRAY,
        )
        groups = (
            _groups(self.gray, gray)
            if self.gray is not None and 0.07 <= stamp - self.stamp <= 2.2
            else []
        )
        old = self.groups
        self.gray, self.stamp, self.groups = gray, stamp, groups
        for center, v in groups:
            for last, u in old:
                if (
                    np.linalg.norm(center - v - last) <= 18
                    and u @ v > 0.65 * np.linalg.norm(u) * np.linalg.norm(v)
                    and np.linalg.norm(u + v) >= 5
                ):
                    return int(round(center[0] * 3)), int(round(center[1] * 3))
        return None
