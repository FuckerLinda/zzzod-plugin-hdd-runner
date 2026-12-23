"""自动变色的场景装置。只把红色光柱和机身同时出现的目标交给导航。"""

from __future__ import annotations

import cv2
import numpy as np

from .schema import Action, Frame


def _beams(red, hsv):
    """窄而亮、近乎竖直的橙红光束。返回下端坐标，单位为半分辨率像素。"""
    thin = cv2.morphologyEx(red, cv2.MORPH_TOPHAT, np.ones((1, 21), np.uint8))
    warm = cv2.inRange(hsv, (0, 42, 180), (21, 255, 255))
    warm |= cv2.inRange(hsv, (174, 45, 180), (179, 255, 255))
    mask = cv2.bitwise_and(warm, cv2.inRange(thin, 22, 255))
    # 去除横梁和灯带的横向连接，容许短遮挡和透视倾斜。
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 1), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((9, 1), np.uint8))
    mask = cv2.dilate(mask, np.ones((3, 3), np.uint8))
    _, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    ends = []
    for idx in np.flatnonzero(stats[:, 3] >= 32):
        x, y, w, h, area = map(int, stats[idx])
        if not idx or w > h * 0.24 + 5 or area > 16 * h:
            continue
        bottom = y + h
        _, cols = np.where(labels[bottom - 10 : bottom, x : x + w] == idx)
        if cols.size:
            ends.append((x + int(np.median(cols)), bottom, h))
    return ends


def red_machines(rgb):
    """返回 (横坐标, 发光环高度, 环宽) 列表，以及遮挡时可短暂跟随的光束横坐标。"""
    half = cv2.resize(rgb[110:950], (960, 420), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(half, cv2.COLOR_RGB2HSV)
    beams = _beams(half[:, :, 0], hsv)
    if not beams:
        return (), ()
    red = cv2.inRange(hsv, (0, 96, 178), (16, 255, 255))
    red |= cv2.inRange(hsv, (174, 96, 178), (179, 255, 255))
    # 发光环中间的橙色横条有断字，按横向补齐。保留原始色点做二次核对。
    stripes = cv2.morphologyEx(red, cv2.MORPH_CLOSE, np.ones((1, 11), np.uint8))
    stripes = cv2.morphologyEx(stripes, cv2.MORPH_OPEN, np.ones((1, 15), np.uint8))
    found = []
    for x, y, w, h, area in cv2.connectedComponentsWithStats(stripes)[2][1:].tolist():
        if not (16 <= w <= 215 and 2 <= h <= 0.27 * w and area > 0.38 * w * h):
            continue
        cx, cy = x + w // 2, y + h // 2
        if cy < 0.44 * w or cy + 0.72 * w >= len(red):
            continue
        if (cx < 235 and cy < 64) or (cx > 734 and cy < 86) or (cx > 680 and cy > 336):
            continue
        paired = [
            bx
            for bx, by, _ in beams
            if abs(bx - cx) < 0.28 * w + 3 and 0.16 * w <= cy - by <= 1.32 * w + 8
        ]
        if not paired:
            continue
        rows = (red[y : y + h, x : x + w] > 0).mean(axis=1)
        if rows.max() < 0.46 or rows.mean() < 0.25:
            continue
        # 发光字带同时有高亮红色和橙色，铁架棱边与下方底座缺少这样的内芯。
        core = half[y : y + h, x : x + w].astype(np.int16)
        r, g, b = cv2.split(core)
        if np.mean((r >= 192) & (r - g > 55) & (g - b > 22)) < 0.11:
            continue
        # 菱形环的上、下两半都亮，中间透出背景。排除实心灯牌和红色外墙。
        pad = max(2, round(0.12 * w))
        gap = round(0.44 * w)
        top = red[cy - gap : cy - pad, x : x + w] > 0
        base = red[cy + pad : cy + gap, x : x + w] > 0
        if not all(
            0.022 <= z.mean() <= 0.49 and z.any(axis=1).mean() >= 0.38
            for z in (top, base)
        ):
            continue
        # 光环下方应有较暗的机身。近处被人物挡住时可由已追踪的光柱补足。
        stem = hsv[cy + gap : cy + round(0.72 * w), cx - pad : cx + pad, 2]
        if np.median(stem) > 174:
            continue
        bx = min(paired, key=lambda b: abs(b - cx))
        found.append((bx * 2, cy * 2 + 110, w * 2))
    return tuple(found), tuple(2 * x for x, _, height in beams if height >= 55)


class ApproachMachine:
    """两帧确认装置。只靠近仍呈红色的机器，不发送交互或攻击。"""

    def __init__(self):
        self.stamp = -1.0
        self.last_seen = -1.0
        self.target: tuple[int, int, int] | None = None
        self.started: float | None = None
        self.expected = 960
        self.skip = False
        self.prev_turn = False

    def _match(self, objects):
        if self.target is None:
            return None
        x, y, w = self.target
        # 转镜后允许较大的横向位移，优先找预期落点附近且大小接近的光环。
        radius = 295 if self.prev_turn else max(115, w)
        return min(
            (
                item
                for item in objects
                if (
                    abs(item[0] - self.expected) <= radius
                    or (
                        self.prev_turn
                        and min(x, self.expected) - 80
                        <= item[0]
                        <= max(x, self.expected) + 80
                    )
                )
                and abs(item[1] - y) <= max(135, w)
                and 0.42 * w <= item[2] <= 2.4 * w
            ),
            key=lambda item: abs(item[0] - self.expected) + abs(item[1] - y),
            default=None,
        )

    def tick(self, f: Frame, now: float, fighting: bool) -> Action | None:
        stamp = f.stamp if f.stamp is not None else now
        if stamp <= self.stamp:
            if self.target is not None and not (fighting or self.skip):
                return Action("wait", "等待新的装置画面")
            return None
        if stamp - self.stamp > 2.5 and self.target is not None:
            self.target = None
            self.started = None
            self.prev_turn = False
        self.stamp = stamp
        if self.skip:
            # 持续不可达的装置不反复抢走控制权，离开该视野后再允许识别。
            if f.machines:
                self.last_seen = now
                return None
            if now - self.last_seen >= 1.4:
                self.skip = False
            return None
        match = self._match(f.machines)
        if self.started is not None and now - self.started >= 10:
            self.started = self.target = None
            self.skip = True
            self.last_seen = now
            return Action("wait", "靠近红色装置超时，恢复原任务")
        if match is not None:
            self.target = match
            self.last_seen = now
            x, _, width = match
            if self.started is None:
                self.started = now
                if fighting:
                    return Action("stop", "确认红色装置，先停止自动战斗")
        else:
            # 正对装置后机身会被人物挡住。只允许已确认的目标短时跟踪同位置的光束。
            beam = min(
                (
                    x
                    for x in f.beams
                    if abs(x - 960) < 180 and abs(x - self.expected) < 125
                ),
                key=lambda x: abs(x - self.expected),
                default=None,
            )
            if (
                self.started is not None
                and beam is not None
                and now - self.last_seen <= 1.8
            ):
                x, width = beam, self.target[2]
            else:
                was_active = self.started is not None
                self.started = self.target = None
                self.prev_turn = False
                if f.machines:
                    self.target = max(
                        f.machines,
                        key=lambda item: item[2] - abs(item[0] - 960) * 0.035,
                    )
                    self.expected = self.target[0]
                    self.last_seen = now
                    if not fighting:
                        return Action("wait", "复核红色装置", wait=0.08)
                if was_active:
                    return Action("wait", "红色装置已不可见，停止靠近", wait=0.10)
                return None
        offset = x - 960
        self.prev_turn = abs(offset) > 170
        if self.prev_turn:
            angle = round(max(-26, min(26, offset * 0.033)), 2)
            self.expected = round(x - angle / 0.035)
            return Action("turn", "对准红色装置", value=angle, wait=0.14)
        steer = round(offset * 0.026, 2) if abs(offset) > 40 else 0
        self.expected = round(x - steer / 0.035)
        return Action(
            "move",
            "靠近红色装置",
            key="w",
            continuous=True,
            sprint=match is not None and width < 96 and abs(offset) < 90,
            value=0.55 if width >= 165 or match is None else 1.1,
            steer=steer,
            wait=0.06,
        )
